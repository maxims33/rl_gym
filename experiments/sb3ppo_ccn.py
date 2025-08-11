# Use with atari python environment
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecFrameStack, SubprocVecEnv
import time
from ale_py import ALEInterface


if __name__=="__main__": # Need this check if using SubprocVecEnv
    # Parallel environments
    vec_env = make_vec_env("ALE/Breakout-v5", n_envs=4, vec_env_cls=SubprocVecEnv)

    # Frame-stacking with 4 frames
#    vec_env = VecFrameStack(vec_env, n_stack=4) # Unclear if improves model performance?

    model = PPO("CnnPolicy", vec_env, verbose=1, tensorboard_log="./breakout/", device="cuda") # Still using cpu!?
    model.learn(total_timesteps=500000)
    model.save("sb3ppo_breakout_model_cnn")

    #del model # remove to demonstrate saving and loading

    #model = PPO.load("sb3ppo_breakout_model_cnn")

    print("Starting Play...")
    obs = vec_env.reset() 
    while True:
        obs, rewards, dones, info = vec_env.step(action) 
        vec_env.render("human")
        time.sleep(0.05)

