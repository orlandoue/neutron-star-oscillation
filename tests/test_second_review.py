import csv
import math
import numpy as np
import pytest
from via1.provenance import RESULTS
from via1.bounds.rate_laws import murca
from via1.bounds.backreaction import law
from via1.eos.urca import _F
from via1.modes.radial_variational import needed

def rows(name):
    with (RESULTS/name).open() as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))

def test_net_modified_urca():
    x=np.array([.1,1.,5.,10.,30.,100.])
    # Independent polylogarithm expression for the forward and reverse phase-space integrals.
    scaled=np.array([_F(t)-_F(-t) for t in x])/murca(x)
    np.testing.assert_allclose(scaled,scaled[0],rtol=1e-10)
    F,dF,Phi=law("murca")
    h=1e-16j
    np.testing.assert_allclose(F(x+h).imag/h.imag,dF(x),rtol=1e-12)
    np.testing.assert_allclose(Phi(x+h).imag/h.imag,F(x),rtol=1e-12)
    assert murca(100)>10*law("quintic")[0](100)

@pytest.mark.parametrize("r",[1.,1.8,3.,2+math.sqrt(3),4.,5.,3+math.sqrt(8),10.,100.])
def test_three_frequencies(r):
    c=(r+1/r)/2
    if c<=2:
        d=max(1.,np.sqrt(c*c-1))
        B=c*d/(d*d+c*c-1)
        w=p=0.
    elif c<=3:
        d=np.sqrt(c+1)
        B,w,p=1/d,(c-2)/(2*c-2),0.
    else:
        d=c-1
        B,w=(c+1)/(3*c-1),(c-1)/(3*c-1)
        p=(B*d-1)/(d-1)
    def loss(x):
        return 1/np.cosh(np.log(r)*np.array([-1.,0,1])[:,None]+x)
    x=np.arccosh(d)
    assert min(loss(np.array([-x,0,x]))@np.array([(1-p)/2,p,(1-p)/2]))==pytest.approx(B,abs=1e-12)
    dual=np.array([(1-w)/2,w,(1-w)/2])@loss(np.linspace(-15,15,5001))
    assert dual.max() <= B+1e-12
    if r==10:
        assert B==pytest.approx(121/283)

def test_variational():
    a=rows("modes_variational.csv")
    assert len(a)==426 and max(float(r["fraction"]) for r in a)<.701
    for eps in [.01,.3,1,3,50]:
        # At the variational threshold the mode ray is tangent to the disk.
        D=needed(2*eps)
        center=1+D*(1+1j*eps)/2
        direction=(1+1j*eps)**2/(1+eps**2)
        z=center*direction.conjugate()
        assert z.real>0
        assert abs(z.imag)==pytest.approx(D*np.hypot(1,eps)/2)

def test_thermal_closures():
    a=rows("eos_closures.csv")
    assert len(a)==324
    bad=[r for r in a if float(r["residue_test"])<0]
    assert len(bad)==1
    r=bad[0]
    assert (r["model"],r["closure"],float(r["T"]),float(r["n_n0"]))==("SLy4","zero_source",10.,3.)
    assert float(r["ratio"])==pytest.approx(1.00372857,abs=1e-7)
    assert max(abs(float(a1["ratio"])-float(a1["matrix_ratio"])) for a1 in a)<1e-8
    checks=[r for r in rows("eos_closure_refine.csv") if float(r['f'])==1]
    assert len(checks)==4 and all(float(r["weight"])<0 and float(r["ratio"])>1.003 for r in checks)

def test_nonreciprocal_loss():
    rng=np.random.default_rng(609)
    for n in [2,3,5,12]:
        I=np.eye(n)
        for _ in range(40):
            j=rng.normal(size=(n,n))
            j=j-j.T
            k=np.linalg.norm(j,2)
            d=np.diag(np.exp(rng.uniform(-3,3,n)))
            x=d@(I+j)@d
            m=1j*np.linalg.inv(x+1j*I)
            loss=(m.imag+m.imag.T)/2
            eig=np.linalg.eigvalsh(loss)
            assert eig[0]>=0 and 2*eig[-1]<=np.hypot(1,k)+1.e-12
    for k in [0.,.03,1.,10.,100.]:
        x=np.array([[1.,k],[-k,1.]])/np.hypot(1,k)
        m=1j*np.linalg.inv(x+1j*np.eye(2))
        assert 2*m[0,0].imag==pytest.approx(np.hypot(1,k))

def test_refined_thermal_stencil():
    r,=rows('eos_stencil_check.csv')
    assert float(r['weight'])<0
    assert float(r['ratio'])==pytest.approx(1.00374929,abs=1.e-7)
    assert abs(float(r['matrix_ratio'])-float(r['ratio']))<1.e-10
