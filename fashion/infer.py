"""Reuse the trained dual coefficients. Requires the training images as kernel anchors."""
from pathlib import Path
import numpy as np
from study import read,extract,predict
ROOT=Path(__file__).resolve().parents[1]

class Clothes:
    def __init__(self,alpha=ROOT/'evidence'/'fashion'/'alpha.npy'):
        self.alpha=np.load(alpha)
        if self.alpha.shape!=(60000,10) or not np.isfinite(self.alpha).all():
            raise ValueError('Unexpected coefficient matrix')
        self.anchors=extract(read('train'))

    def scores(self,gray):
        gray=np.asarray(gray)
        if gray.dtype!=np.uint8 or gray.ndim!=3 or gray.shape[1:]!=(28,28) or not len(gray):
            raise ValueError("Expected a nonempty N by 28 by 28 uint8 array")
        return predict(extract(gray),self.anchors,self.alpha)

if __name__=='__main__':
    model=Clothes()
    x=read('t10k')
    wanted=np.load(ROOT/'evidence'/'fashion'/'scores.npy')
    # Deterministic sample across all 10,000 test positions without reading the labels.
    ids=np.linspace(0,len(x)-1,128).astype(int)
    s=model.scores(x[ids])
    print('Maximum absolute score difference',float(np.abs(s-wanted[ids]).max()))
    np.testing.assert_array_equal(s.argmax(1),wanted[ids].argmax(1))
    print('128 prediction checks passed')
