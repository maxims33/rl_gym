# Use with env python environment
#import gymnasium as gym
import gym as gym # Using gym instead of gymnasium - shimmy installed

from stable_baselines3 import PPO
#from stable_baselines3.common.env_util import make_vec_env

# Parallel environments
#vec_env = make_vec_env("ALE/Breakout-v5", n_envs=4)

# Using gym instead of VecEnv
# For training
#vec_env=gym.make("ALE/Breakout-v5", full_action_space=False, repeat_action_probability=0.1, obs_type='rgb')
# For playing
vec_env=gym.make("ALE/Breakout-v5", render_mode='human', obs_type='rgb')

#model = PPO("CnnPolicy", vec_env, verbose=1, tensorboard_log="./breakout/")
#model.learn(total_timesteps=25000)
#model.save("sb3ppo_breakout_model_cnn")

#del model # remove to demonstrate saving and loading

model = PPO.load("sb3ppo_breakout_model_cnn")

print("Starting Play...")
#obs = vec_env.reset() # Using gym instead of VecEnv
obs, info = vec_env.reset()
while True:
    action, _states = model.predict(obs)
    #obs, rewards, dones, info = vec_env.step(action) # Using gym instead of VecEnv

    obs, rewards, terminated, truncated, info = vec_env.step(action)
    #vec_env.render("human")
    vec_env.render()
