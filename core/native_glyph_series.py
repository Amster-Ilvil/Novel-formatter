"""Workspace-owned series registry; the only application path to a managed glyph bank."""
from pathlib import Path
import uuid
from core.project_workspace import ProjectWorkspaceManager
from core.native_glyph_workspace import (bank_lock, dump, read, init_bank, load_bank,
    scan_book, apply_decisions, ident, validate_entry, sha, PROFILE, verify_source_hashes)
import json

class GlyphSeries:
    def __init__(self, workspace):
        self.workspace=Path(workspace).expanduser().resolve()
        self.root=self.workspace/'glyph_series'
        self.registry=self.root/'registry.json'
        if self.root.resolve()!=self.root: raise ValueError('系列目录不能是重定向路径')
        self.manager=ProjectWorkspaceManager(self.workspace)

    def _read(self):
        if not self.registry.exists():return {'schema':1,'series':{},'members':{}}
        v=read(self.registry)
        if v.get('schema')!=1:raise ValueError('不支持的系列注册表版本')
        return v

    def _series(self,v,sid):
        if not isinstance(sid,str) or len(sid)!=32 or any(c not in '0123456789abcdef' for c in sid) or sid not in v['series']:raise ValueError('系列不存在')
        return v['series'][sid]

    def project(self,project):
        if not project:raise ValueError('请先在工作区打开或导入单本项目')
        p=Path(project).expanduser().resolve()
        if p.parent!=self.manager.projects_root.resolve():raise ValueError('请先将项目导入当前工作区 projects 目录')
        info=self.manager._read_project_info(p)
        if info is None:raise ValueError('无效工作区项目')
        # A manually copied project with duplicate ID must not inherit another book's membership.
        if sum(i.project_id==info.project_id for i in self.manager.list_projects())!=1:raise ValueError('项目ID重复，请通过工作区导入项目')
        return p,info.project_id

    def snapshot(self):return self._read()
    def create(self,name):
        name=str(name).strip()
        if not name or len(name)>200:raise ValueError('请输入系列名称')
        with bank_lock(self.registry):
            v=self._read()
            if any(s['name'].casefold()==name.casefold() for s in v['series'].values()):raise ValueError('系列名称已存在')
            sid=uuid.uuid4().hex;v['series'][sid]={'name':name,'enabled':False,'epoch':uuid.uuid4().hex};dump(self.registry,v);return sid

    def enable(self,sid,enabled):
        with bank_lock(self.registry):
            v=self._read();s=self._series(v,sid)
            if s['enabled']!=bool(enabled):
                s['enabled']=bool(enabled);s['epoch']=uuid.uuid4().hex;dump(self.registry,v)

    def join(self,project,sid):
        with bank_lock(self.registry):
            _,pid=self.project(project);v=self._read();s=self._series(v,sid);old=v['members'].get(pid)
            if s.get('single_project_id') and s['single_project_id']!=pid:raise ValueError('单本专用字库不能接纳其他项目')
            if old and old['series_id']==sid:return
            v['members'][pid]={'series_id':sid,'epoch':uuid.uuid4().hex};dump(self.registry,v)

    def create_single(self,project):
        """Explicit opt-in, project-private bank outside projects. No sharing."""
        with bank_lock(self.registry):
            p,pid=self.project(project);v=self._read()
            if pid in v['members']:raise ValueError('此书已加入系列；请先退出再启用单本模式')
            sid=next((k for k,s in v['series'].items() if s.get('single_project_id')==pid),None)
            if sid is None:
                sid=uuid.uuid4().hex;v['series'][sid]={'name':'单本 · '+p.name+' · '+pid[:8],'enabled':True,'epoch':uuid.uuid4().hex,'single_project_id':pid}
            else:
                v['series'][sid]['enabled']=True;v['series'][sid]['epoch']=uuid.uuid4().hex
            v['members'][pid]={'series_id':sid,'epoch':uuid.uuid4().hex};dump(self.registry,v);return sid

    def leave(self,project):
        with bank_lock(self.registry):
            _,pid=self.project(project);v=self._read()
            if v['members'].pop(pid,None) is not None:dump(self.registry,v)

    def bank_path(self,sid):
        self._series(self._read(),sid)
        p=self.root/sid/'bank.json'
        if p.resolve()!=p:raise ValueError('字库目录不能是重定向路径')
        return p

    def _managed_bank(self,path,sid):
        b=load_bank(path)
        if not b.get('managed') or b['series_id']!=sid:raise ValueError('字库不属于当前系列，请通过系列管理导入，不要手工替换 bank.json')
        return b

    def _binding(self,project,v):
        p,pid=self.project(project);m=v['members'].get(pid)
        if not m:raise ValueError('此书尚未加入系列，请在工作区系列管理中加入')
        sid=m['series_id'];s=self._series(v,sid)
        if not s['enabled']:raise ValueError('此系列尚未启用字形库收集')
        return p,{'series_id':sid,'project_id':pid,'membership_epoch':m['epoch'],'series_epoch':s['epoch']}

    def context(self,project):
        p,b=self._binding(project,self._read());bank=self.bank_path(b['series_id']);out=p/'artifacts'/'native_glyph'
        if out.resolve()!=out:raise ValueError('输出目录不能是重定向路径')
        return p,bank,out,b

    def scan(self,project,*,first=None,last=None,progress=None,expected_binding=None,page_names=None):
        with bank_lock(self.registry):
            p,bank,out,b=self.context(project)
            if expected_binding is not None and expected_binding!=b:raise ValueError('系列归属或开关已变化，请重新打开工作台')
            if not bank.exists():init_bank(bank,series_id=b['series_id'],managed=True)
            else:self._managed_bank(bank,b['series_id'])
            return scan_book(p,bank,out,first=first,last=last,progress=progress,binding=b,page_names=page_names)

    def task_context(self,project):
        p,bank,out,b=self.context(project)
        task=read(out/'glyph_task.json')
        if task.get('binding')!=b:raise ValueError('系列、项目归属或开关已变更，请重新扫描')
        live=self._managed_bank(bank,b['series_id'])
        if sha(json.dumps(live,ensure_ascii=False,separators=(',',':')).encode())!=task.get('bank_sha256'):raise ValueError('共享字库已更新，请重新扫描后核准')
        return bank,out,task,b

    def apply(self,project,decisions,*,confirm=False):
        with bank_lock(self.registry):
            bank,out,task,b=self.task_context(project)
            verify_source_hashes(project,task.get('source_hashes'))
            return apply_decisions(bank,out,decisions,confirm=confirm,binding=b)

    def import_seed(self,sid,seed):
        """Explicit series import, atomically append nonconflicting validated entries."""
        with bank_lock(self.registry):
            s=self._series(self._read(),sid)
            if not s['enabled']:raise ValueError('先启用系列字形库收集')
            p=self.bank_path(sid)
            incoming=read(seed)
            if isinstance(incoming,dict) and incoming.get('profile',PROFILE)!=PROFILE:raise ValueError('导入字库版面配置不兼容')
            if not p.exists():return init_bank(p,seed,series_id=sid,managed=True)
            incoming=incoming['entries'] if isinstance(incoming,dict) else incoming
            with bank_lock(p):
                bank=self._managed_bank(p,sid);existing={ident(r):r for r in bank['entries']};new={}
                for r in incoming:
                    validate_entry(r);k=ident(r);prior=existing.get(k) or new.get(k)
                    if prior and prior['reference']!=r['reference']:raise ValueError('导入字库存在冲突标签，未写入任何内容')
                    if not prior:new[k]=r
                if new:
                    h=sha(json.dumps(bank,ensure_ascii=False,separators=(',',':')).encode());dump(p.with_name('bank.history')/(h+'.json'),bank)
                    bank['entries'].extend(new.values());dump(p,bank)
                return len(new)

    def export_bank(self,sid,target):
        with bank_lock(self.registry):
            p=self.bank_path(sid);target=Path(target).expanduser().resolve()
            if target.is_relative_to(self.manager.projects_root.resolve()) or target.is_relative_to(self.root.resolve()):raise ValueError('请选择系列库和项目目录之外的导出位置')
            bank=self._managed_bank(p,sid);portable={k:v for k,v in bank.items() if k!='managed'}
            dump(target,portable);return len(bank['entries'])
