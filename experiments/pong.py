# Use with atari python environment
import gymnasium as gym
from stable_baselines3 import A2C
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

from ale_py import ALEInterface
ale = ALEInterface()

# multi-worker training (n_envs=4 => 4 environments)
vec_env = make_atari_env("PongNoFrameskip-v4", n_envs=4, seed=0)

# Frame-stacking with 4 frames
vec_env = VecFrameStack(vec_env, n_stack=4)


#model = PPO("CnnPolicy", vec_env, verbose=1, tensorboard_log="./pong/")
#model = PPO("MlpPolicy", vec_env, verbose=1, tensorboard_log="./pong/")
model = A2C("CnnPolicy", vec_env, verbose=1, tensorboard_log="./pong/")

model.learn(total_timesteps=25000)
model.save("pong_model")

#del model # remove to demonstrate saving and loading

#model = PPO.load("pong_model")
#model = A2C.load("pong_model")

obs = vec_env.reset() 
while True:
    # Unclear on how to play two players
    action, _states = model.predict(obs,deterministic=False)

    obs, rewards, done, info = vec_env.step(action)
    vec_env.render("human")
