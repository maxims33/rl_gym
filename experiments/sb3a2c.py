import gymnasium as gym
from stable_baselines3 import A2C
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack
import time
from ale_py import ALEInterface

vec_env = make_atari_env("ALE/Breakout-v5", seed=0)

# Frame-stacking with 4 frames
vec_env = VecFrameStack(vec_env, n_stack=4)


#model = PPO("MlpPolicy", vec_env, verbose=1, tensorboard_log="./breakout/")
model = A2C("CnnPolicy", vec_env, verbose=1, tensorboard_log="./breakout/")

model.learn(total_timesteps=1000000)
model.save("breakout_model")

#del model # remove to demonstrate saving and loading

#model = PPO.load("breakout_model")
#model = A2C.load("breakout_model")

obs = vec_env.reset() 
while True:
    action, _states = model.predict(obs,deterministic=False)

    obs, rewards, done, info = vec_env.step(action)
    vec_env.render("human")
    time.sleep(0.05)
