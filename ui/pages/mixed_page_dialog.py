"""Manual marking UI; preview uses display coordinates, output uses original pixels."""
from PySide6.QtCore import Qt,QRectF,Signal
from PySide6.QtGui import QPixmap,QPainter,QColor,QPen
from PySide6.QtWidgets import (QDialog,QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QSpinBox,QCheckBox,QDialogButtonBox,QMessageBox)

class Preview(QWidget):
    boundsChanged=Signal(int,int)
    def __init__(self,path,parent=None):
        super().__init__(parent);self.pix=QPixmap(str(path));self.drag=None;self.strips=[];self.values=(0,self.pix.width(),0,self.pix.height(),True,False,0,self.pix.height());self.setMinimumSize(320,400)
        if self.pix.isNull():raise ValueError('无法加载原图')
    def image_rect(self):
        s=min(self.width()/self.pix.width(),self.height()/self.pix.height());w=self.pix.width()*s;h=self.pix.height()*s
        return QRectF((self.width()-w)/2,(self.height()-h)/2,w,h)
    def xpixel(self,x):
        r=self.image_rect();return max(0,min(self.pix.width(),round((x-r.x())/r.width()*self.pix.width())))
    def paintEvent(self,event):
        p=QPainter(self);r=self.image_rect();p.drawPixmap(r,self.pix,QRectF(self.pix.rect()));l,rr,t,b,left,right,at,ab=self.values;sx=r.width()/self.pix.width();sy=r.height()/self.pix.height()
        def region(x1,x2,color,yt=t,yb=b):
            q=QRectF(r.x()+x1*sx,r.y()+yt*sy,(x2-x1)*sx,(yb-yt)*sy);p.fillRect(q,QColor(*color,45));p.setPen(QPen(QColor(*color),2));p.drawRect(q)
        if rr>l:region(l,rr,(0,126,112),at,ab)
        if left and l>0:region(0,l,(35,85,215))
        if right and rr<self.pix.width():region(rr,self.pix.width(),(35,85,215))
        # Thin outlines show independent detected ink strips, not crop bounds.
        for x1,x2 in self.strips:
            if (left and x2<=l) or (right and x1>=rr):
                p.setPen(QPen(QColor(35,85,215),1,Qt.DashLine));p.drawRect(QRectF(r.x()+x1*sx,r.y()+t*sy,(x2-x1)*sx,(b-t)*sy))
    def mousePressEvent(self,e):
        if e.button()==Qt.LeftButton and self.image_rect().contains(e.position()):self.drag=self.xpixel(e.position().x())
    def mouseReleaseEvent(self,e):
        if self.drag is not None:
            a,b=sorted((self.drag,self.xpixel(e.position().x())));self.drag=None
            if b>a:self.boundsChanged.emit(a,b)

class MixedPageDialog(QDialog):
    def __init__(self,path,parent=None,*,proposal=None):
        super().__init__(parent);self.setWindowTitle('人工标记图文混合页');self.resize(940,720)
        self.preview=Preview(path,self);w,h=self.preview.pix.width(),self.preview.pix.height()
        root=QVBoxLayout(self);root.addWidget(QLabel('在原图上横向拖出插图的左右边界。绿色＝插图，蓝色＝正文。仅选中有正文的一侧。'))
        row=QHBoxLayout();root.addLayout(row,1);row.addWidget(self.preview,3);form=QFormLayout();row.addLayout(form,2)
        def spin(maximum,value):
            s=QSpinBox();s.setRange(0,maximum);s.setValue(value);s.valueChanged.connect(self.refresh);return s
        self.left=spin(w,0);self.right=spin(w,w);self.top=spin(h,0);self.bottom=spin(h,h);self.art_top=spin(h,0);self.art_bottom=spin(h,h)
        for label,control in [('插图左边界',self.left),('插图右边界',self.right),('正文上边界',self.top),('正文下边界',self.bottom),('插图上边界',self.art_top),('插图下边界',self.art_bottom)]:form.addRow(label,control)
        self.left_text=QCheckBox('左侧有正文（插图之后）');self.left_text.setChecked(False);self.right_text=QCheckBox('右侧有正文（插图之前）')
        for c in (self.left_text,self.right_text):c.toggled.connect(self.refresh);form.addRow(c)
        help=QLabel('将生成右侧正文 → 纯插图 → 左侧正文（仅生成勾选项）。原图不修改。已有 OCR 项目拆页后坐标失效，须重新 OCR；旧版本仍保留。');help.setWordWrap(True);form.addRow(help)
        buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel);buttons.button(QDialogButtonBox.Ok).setText('确认标记并拆页');buttons.accepted.connect(self.validate);buttons.rejected.connect(self.reject);root.addWidget(buttons)
        self.preview.boundsChanged.connect(self.set_bounds)
        # Suggest only; confirmation remains explicit, original preserved.
        try:
            from PIL import Image
            from core.mixed_page_suggest import suggest_mixed_page
            if proposal is None:
                with Image.open(path) as im:suggest=suggest_mixed_page(im)
            else:suggest=proposal
            if suggest:
                for widget,key in ((self.left,'art_left'),(self.right,'art_right'),(self.top,'top'),(self.bottom,'bottom'),(self.art_top,'art_top'),(self.art_bottom,'art_bottom')):widget.setValue(suggest[key])
                self.left_text.setChecked(suggest['left_text']);self.right_text.setChecked(suggest['right_text'])
                self.preview.strips=suggest['left_strips']+suggest['right_strips']
                status=QLabel(('左右两侧均有正文。' if suggest['left_text'] and suggest['right_text'] else '已预填图文区域。')+'虚线为候选墨迹带（可能含振假名）。请核对后确认。'+'；'.join(suggest['warnings']));status.setWordWrap(True);form.addRow(status)
            else:
                status=QLabel('未找到可靠建议。请拖出插图边界，并明确勾选实际有正文的一侧或两侧。');status.setWordWrap(True);form.addRow(status)
        except Exception:
            status=QLabel('未能自动建议，仍可手动标记。');form.addRow(status)
        self.refresh()
    def set_bounds(self,a,b):
        self.left.setValue(a);self.right.setValue(b)
        # Do not infer that every margin contains text: user chooses sides.
        if a==0:self.left_text.setChecked(False)
        if b==self.preview.pix.width():self.right_text.setChecked(False)
    def options(self):return dict(art_left=self.left.value(),art_right=self.right.value(),top=self.top.value(),bottom=self.bottom.value(),left_text=self.left_text.isChecked(),right_text=self.right_text.isChecked(),art_top=self.art_top.value(),art_bottom=self.art_bottom.value())
    def refresh(self,*_):
        if not hasattr(self,'right_text'):return
        o=self.options();self.preview.values=tuple(o.values());self.preview.update()
    def validate(self):
        o=self.options();w,h=self.preview.pix.width(),self.preview.pix.height();l,r,t,b,lt,rt,at,ab=o.values()
        if not (0<=l<r<=w and 0<=t<b<=h and 0<=at<ab<=h and (lt or rt) and (not lt or l>0) and (not rt or r<w)):
            QMessageBox.warning(self,'区域无效','请确认插图边界及非空正文区域。');return
        excluded=[(x1,x2) for x1,x2 in self.preview.strips if not ((lt and x2<=l) or (rt and x1>=r))]
        if excluded and QMessageBox.question(self,'可能遗漏正文','当前区域将排除检测到的候选墨迹带。请确认这些墨迹属于插图或不应识别。仍然拆页？',QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            return
        self.accept()
