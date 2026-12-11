# T12: A fixed residual beats the learned allocator
Same bounded search as T11, called for exactly 8 of every 40 histories in each budgeted arm. Percentages average 4/5-key held-out histories, both write rules, and both precision settings with equal weight. Six paired seeds 811–816, 320 histories per combination per seed. Rescue/harm are percentages of all histories, not just selected ones.
 
| Policy | All keys correct | Rescue | Harm |
| --- | ---: | ---: | ---: |
| Always fast | 58.33% | 0% | 0% |
| Random 20% | 60.20% | 3.14% | 1.27% |
| Small ridge margin first | 61.42% | 5.36% | 2.27% |
| High reconstruction residual first | 63.22% | 6.40% | 1.51% |
| Learned feature selector | 62.56% | 5.48% | 1.25% |
| CMM-derived learned selector | 60.37% | 3.33% | 1.30% |
| Always slow | 68.01% | 16.09% | 6.41% |
| Infeasible label-aware 20% oracle | 71.20% | 12.87% | 0% |
 
The learned selector beats random by +2.36 pp (6/6), the margin by +1.14 pp (5/6), but loses to fixed residual by −0.66 pp (descriptive paired bootstrap 95% −1.20 to −0.12 pp; 1/6 wins). It therefore fails the preregistered gate. On the unseen coarser grid the order also holds: fixed residual 53.37%, learned 52.62%, random 50.98%. Fixed residual improved +3.02 pp over random descriptively, but was a comparator, not the formal promotion candidate. The label-aware oracle can exceed all-slow because it avoids making correct fast predictions wrong.
 
Measured sample mean milliseconds per history (first block, 3 repeats, concurrent CPU; includes feature/selector and executed decoder time): fast 0.0074, full search 0.0631, random 0.0456, residual 0.0490, learned features 0.0532, CMM selector 0.2349. Calling the expensive path only 20% of the time does not imply an 80% end-to-end time saving. Timing figures are not universal. Train budget: 160 updates × 32 histories for both learned arms. Feature MLP 361 params; pinned CMM-derived selector 3,474, no plastic feedback, and both upstream HEADs and six source blobs checked.
