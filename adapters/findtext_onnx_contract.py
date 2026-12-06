"""Negotiate the installed static ONNX contract without editing upstream or weights."""
from __future__ import annotations


def _tensor(entries, name, dtype, rank):
    match = [x for x in entries if x.name == name]
    if len(match) != 1:
        raise ValueError(f'findtext ONNX missing/duplicate tensor {name}')
    item = match[0]
    shape = tuple(item.shape)
    if item.type != dtype or len(shape) != rank or any(type(v) is not int or v <= 0 for v in shape):
        raise ValueError(f'findtext ONNX unsupported {name}: {shape}, {item.type}')
    return shape


def inspect_contract(encoder, decoder, feature_dim):
    ei = _tensor(encoder.get_inputs(), 'encoder_input', 'tensor(float)', 3)
    eo = _tensor(encoder.get_outputs(), 'encoder_output', 'tensor(float)', 3)
    di = _tensor(decoder.get_inputs(), 'encoder_output', 'tensor(float)', 3)
    dt = _tensor(decoder.get_inputs(), 'decoder_input', 'tensor(int64)', 2)
    em = _tensor(encoder.get_inputs(), 'key_mask', 'tensor(float)', 4)
    dm = _tensor(decoder.get_inputs(), 'key_mask', 'tensor(float)', 4)
    n = ei[1]
    if (ei != (1,n,feature_dim) or eo != di or eo[:2] != (1,n) or dt != (1,n)
            or not 16 <= n <= 4096 or em not in ((1,1,1,n),(1,1,n,n))
            or dm not in ((1,1,1,n),(1,1,n,n))):
        raise ValueError(f'findtext ONNX incompatible encoder/decoder: {ei}, {eo}, {di}, {dt}, {em}, {dm}')
    return n, em, dm


class _MaskSession:
    def __init__(self, session, mask_shape):
        self.session = session
        self.mask_shape = mask_shape

    def __getattr__(self, name):
        return getattr(self.session, name)

    def run(self, output_names, input_feed, *args, **kwargs):
        import numpy as np
        feeds = dict(input_feed)
        mask = feeds['key_mask']
        n = self.mask_shape[-1]
        if mask.shape != (1,1,1,n) or mask.dtype != np.float32:
            raise ValueError(f'findtext unexpected upstream mask {mask.shape}, {mask.dtype}')
        # Duplicate the same key padding bias for every query, preserving -inf.
        feeds['key_mask'] = np.ascontiguousarray(np.broadcast_to(mask, self.mask_shape))
        return self.session.run(output_names, feeds, *args, **kwargs)


def adapt_onnx_processor(processor):
    base = processor.call_OCR.__func__.__globals__
    backend = processor.call_transformer.__func__.__globals__
    enc = processor.onnx_transformer_encoder
    dec = processor.onnx_transformer_decoder
    n, em, dm = inspect_contract(enc, dec, base['encoder_dim'])
    # Upstream chunk sizing budgets Ruby markup with max_encoderlen.
    for modulo in backend['modulo_list']:
        out = _tensor(dec.get_outputs(), f'modulo_{modulo}', 'tensor(float)', 3)
        if out != (1,n,modulo):
            raise ValueError(f'findtext ONNX incompatible decoder output {out}')
    old = (base['max_encoderlen'], backend['max_decoderlen'])
    if em == dm == (1,1,1,n) and old == (n,n):
        return {'sequence_length': n, 'adapted': False}
    base['max_encoderlen'] = n
    backend['max_decoderlen'] = n
    processor.onnx_transformer_encoder = _MaskSession(enc, em)
    processor.onnx_transformer_decoder = _MaskSession(dec, dm)
    return {'sequence_length': n, 'source_lengths': list(old), 'encoder_mask':list(em), 'decoder_mask':list(dm), 'adapted':True}
