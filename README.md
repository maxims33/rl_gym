

Setup for Stable Baselines3 - Atari

```
pip install gymnasium[atari, accept_rom_license]
pip install stable-baselines3[extra]
? pip install autorom
```


```
? AutoROM --accept-license
```

```python
from ale_py import ALEInterface
? ale = ALEInterface()
```

For CUDA support:
```
pip install torch --upgrade --index-url https://download.pytorch.org/whl/cu118
```
