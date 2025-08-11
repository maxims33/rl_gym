import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack, VecVideoRecorder, DummyVecEnv
import time
from ale_py import ALEInterface

#vec_env = DummyVecEnv([lambda: gym.make(env_id, render_mode="rgb_array")])

vec_env = make_atari_env("ALE/Breakout-v5", seed=0)

# Record the video starting at the first step
vec_env = VecVideoRecorder(vec_env, "videos",
                       record_video_trigger=lambda x: x == 0, video_length=1000,
                       name_prefix=f"breakout_model_dqn")


#vec_env = gym.wrappers.RecordVideo(vec_env, f"videos/breakout_model_dqn")

# Frame-stacking with 4 frames
#vec_env = VecFrameStack(vec_env, n_stack=1)


model = DQN("CnnPolicy", vec_env, verbose=1, tensorboard_log="./breakout/")

model.learn(total_timesteps=50000)
model.save("breakout_model_dqn")

#del model # remove to demonstrate saving and loading

#model = DQN.load("breakout_model_dqn")

obs = vec_env.reset() 
while True:
    action, _states = model.predict(obs,deterministic=False)

    obs, rewards, done, info = vec_env.step(action)
    vec_env.render("human")
    time.sleep(0.05)
