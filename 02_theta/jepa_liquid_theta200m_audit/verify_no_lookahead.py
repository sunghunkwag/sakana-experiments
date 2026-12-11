import torch
import pilot
torch.manual_seed(71)
torch.set_num_threads(3)
m=pilot.Hybrid().eval()
x,y,d=pilot.make(5301,2,(0,),16)
xx=x.clone()
dd=d.clone()
# Index 8 is the first future observation for the seventh prediction.
xx[:,8:] += 50
dd[:,8:] *= 40
with torch.no_grad():
  h,_=m(x,d)
  hh,_=m(xx,dd)
  assert torch.equal(h[:,:7],hh[:,:7])
  assert not torch.allclose(h[:,7:],hh[:,7:])
  params=sum(p.numel() for p in m.parameters())
  print(dict(identical_before_changed_future=True, changed_afterwards=True,hybrid_parameters=params,
    jepa_parameters=sum(p.numel() for p in m.jepa.parameters()),cfc_parameters=sum(p.numel() for p in m.cell.parameters())))
