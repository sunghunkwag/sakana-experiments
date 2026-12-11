# Verify packed evaluation against a sequential internal state with no full-history register.
from t30 import PARITY
for program in range(64):
    for history in range(64):
        state=0
        for step in range(3):
            source=(history>>(step*2))&3
            mask=(program>>(step*2))&3
            state^=(source&mask).bit_count()%2
        assert state==int(PARITY[program&history])
print("All 4,096 one-bit program/history pairs agree with the sequential interpretation.")
