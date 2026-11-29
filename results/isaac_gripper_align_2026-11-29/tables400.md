# 400-seed Isaac, compliant contact (k=3e4 N/m, c=300 N s/m) vs rigid (11-28) vs MuJoCo (11-28)

| arm | n | MuJoCo | Isaac rigid | Isaac compliant |
|---|---|---|---|---|
| script | 400 | 395 | 383 | 395 |
| r1 it60 | 400 | 383 | 374 | 380 |

Paired, per seed (wins = first arm lifts and second fails; exact two-sided McNemar):

| pair | n | lifted A | lifted B | A only | B only | p |
|---|---|---|---|---|---|---|
| script compliant vs script rigid | 400 | 395 | 383 | 12 | 0 | 0.0004883 |
| r1 compliant vs r1 rigid | 400 | 380 | 374 | 8 | 2 | 0.1094 |
| script compliant vs script MuJoCo | 400 | 395 | 395 | 1 | 1 | 1 |
| r1 compliant vs r1 MuJoCo | 400 | 380 | 383 | 5 | 8 | 0.5811 |
| r1 compliant vs script compliant | 400 | 380 | 395 | 0 | 15 | 6.104e-05 |
| r1 rigid vs script rigid | 400 | 374 | 383 | 9 | 18 | 0.1221 |
| r1 MuJoCo vs script MuJoCo | 400 | 383 | 395 | 0 | 12 | 0.0004883 |
