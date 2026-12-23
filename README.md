# CLIP-LMC

[CLIP-Driven Lifelong multi-view clustering](https://doi.org/10.1016/j.patcog.2026.113425) · Pattern Recognition, 2026

## Quick start

By default, the Oxford implementation runs the main experiment using the included pretrained weights.

```bash
git clone https://github.com/WarriorCV/CLIP-LMC.git
cd CLIP-LMC
python -m pip install -r requirements.txt
python main.py
```

To train from scratch with seed 11, run

```bash
python main.py -one
```
