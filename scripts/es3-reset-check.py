#!/usr/bin/env python3
"""Replays the ES 3.0 part of dEQP's glu::resetState (framework/opengl/gluStateReset.cpp)
through libgl_wgpu_egl.so and lists every call that raises a GL error. dEQP ends its
session after any case whose reset errors, so this must print 0 errors for one-session
dEQP-GLES3 runs.

  scripts/es3-reset-check.py [path/to/libgl_wgpu_egl.so]   (default $CARGO_TARGET_DIR/release)
"""
import ctypes as C, os, sys
from pathlib import Path
target = Path(os.environ.get("CARGO_TARGET_DIR") or Path(__file__).resolve().parent.parent / "target")
L = C.CDLL(sys.argv[1] if len(sys.argv) > 1 else str(target / "release" / "libgl_wgpu_egl.so"))
for n in "eglGetDisplay eglCreatePbufferSurface eglCreateContext".split(): getattr(L,n).restype=C.c_void_p
d=C.c_void_p(L.eglGetDisplay(None)); L.eglInitialize(d,None,None)
cfg=C.c_void_p(); n=C.c_int()
L.eglChooseConfig(d,(C.c_int*5)(0x3040,0x40,0x3033,1,0x3038),C.byref(cfg),1,C.byref(n))
s=C.c_void_p(L.eglCreatePbufferSurface(d,cfg,(C.c_int*5)(0x3057,64,0x3056,64,0x3038)))
c=C.c_void_p(L.eglCreateContext(d,cfg,None,(C.c_int*5)(0x3098,3,0x30FB,0,0x3038)))
assert L.eglMakeCurrent(d,s,s,c)
bad=[]
def call(label, f, *a):
    f(*a); e=L.glGetError()
    if e: bad.append((hex(e),label))
f=C.c_float
T2D,CUBE,T3D,TARR=0x0DE1,0x8513,0x806F,0x8C1A
for t,name in [(T2D,'2D'),(CUBE,'CUBE'),(T3D,'3D'),(TARR,'2D_ARRAY')]:
    call(f'bindTexture({name},0)',L.glBindTexture,t,0)
    if t in (T3D,TARR): call(f'texImage3D({name},0x0)',L.glTexImage3D,t,0,0x1908,0,0,0,0,0x1908,0x1401,None)
    for p,v,nm in [(0x8E42,0x1903,'SWIZZLE_R'),(0x8E43,0x1904,'SWIZZLE_G'),(0x8E44,0x1905,'SWIZZLE_B'),(0x8E45,0x1906,'SWIZZLE_A'),(0x813C,0,'BASE_LEVEL'),(0x813D,1000,'MAX_LEVEL'),(0x884C,0,'COMPARE_MODE'),(0x884D,0x0203,'COMPARE_FUNC'),(0x2801,0x2702,'MIN_FILTER'),(0x2800,0x2601,'MAG_FILTER'),(0x2802,0x2901,'WRAP_S'),(0x2803,0x2901,'WRAP_T'),(0x8072,0x2901,'WRAP_R')]:
        if nm=='WRAP_R' and t not in (T3D,): continue
        call(f'texParameteri({name},{nm})',L.glTexParameteri,t,p,v)
    for p,v,nm in [(0x813A,-1000.0,'MIN_LOD'),(0x813B,1000.0,'MAX_LOD')]:
        call(f'texParameterf({name},{nm})',L.glTexParameterf,t,p,f(v))
L.glActiveTexture(0x84C0)
call('bindSampler(0,0)',L.glBindSampler,0,0)
for p,nm in [(0x0D02,'PACK_ROW_LENGTH'),(0x0D03,'PACK_SKIP_ROWS'),(0x0D04,'PACK_SKIP_PIXELS'),(0x0CF2,'UNPACK_ROW_LENGTH'),(0x0CF3,'UNPACK_SKIP_ROWS'),(0x0CF4,'UNPACK_SKIP_PIXELS'),(0x806E,'UNPACK_IMAGE_HEIGHT'),(0x806D,'UNPACK_SKIP_IMAGES')]:
    call(f'pixelStorei({nm})',L.glPixelStorei,p,0)
for t,nm in [(0x8F36,'COPY_READ'),(0x8F37,'COPY_WRITE'),(0x88EB,'PIXEL_PACK'),(0x88EC,'PIXEL_UNPACK'),(0x8C8E,'TRANSFORM_FEEDBACK'),(0x8A11,'UNIFORM')]:
    call(f'bindBuffer({nm}_BUFFER,0)',L.glBindBuffer,t,0)
v=(C.c_int*4)()
call('getIntegerv(MAX_UNIFORM_BUFFER_BINDINGS)',L.glGetIntegerv,0x8A2F,v)
call('bindBufferBase(UNIFORM_BUFFER,0,0)',L.glBindBufferBase,0x8A11,0,0)
call('getIntegerv(MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS)',L.glGetIntegerv,0x8C8B,v)
call('bindBufferBase(TRANSFORM_FEEDBACK_BUFFER,0,0)',L.glBindBufferBase,0x8C8E,0,0)
call('bindVertexArray(0)',L.glBindVertexArray,0)
call('vertexAttribDivisor(0,0)',L.glVertexAttribDivisor,0,0)
call('bindTransformFeedback(TRANSFORM_FEEDBACK,0)',L.glBindTransformFeedback,0x8E22,0)
b=(C.c_ubyte*1)()
call('getBooleanv(TRANSFORM_FEEDBACK_ACTIVE)',L.glGetBooleanv,0x8E24,b)
call('disable(PRIMITIVE_RESTART_FIXED_INDEX)',L.glDisable,0x8D69)
call('disable(RASTERIZER_DISCARD)',L.glDisable,0x8C89)
call('hint(FRAGMENT_SHADER_DERIVATIVE_HINT)',L.glHint,0x8B8B,0x1100)
for t,nm in [(0x8C2F,'ANY_SAMPLES_PASSED'),(0x8D6A,'ANY_SAMPLES_PASSED_CONSERVATIVE'),(0x8C88,'TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN')]:
    call(f'getQueryiv({nm},CURRENT_QUERY)',L.glGetQueryiv,t,0x8865,v)
db=(C.c_uint*1)(0x0405)
call('drawBuffers(1,{BACK})',L.glDrawBuffers,1,db)
call('readBuffer(BACK)',L.glReadBuffer,0x0405)
for e,l in bad: print(e,l)
print(len(bad), 'errors')
sys.exit(1 if bad else 0)
