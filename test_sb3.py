#TODO align with train_sb3
import argparse
import gymnasium as gym
from stable_baselines3 import PPO, SAC, TD3, DQN, A2C
from stable_baselines3.common.vec_env import (
        VecFrameStack, 
        VecVideoRecorder, 
        DummyVecEnv
)
from ale_py import ALEInterface

# Function to parse the arguments provided on the command line
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_name", type=str, default="CarRacing-v3", help="Name of the Gym environment")
    parser.add_argument("--render_mode", type=str, default="human", choices=["human", "rgb_array"], help="The render mode")
    parser.add_argument("--load_model", type=str, help="Path to save or load the model")
    parser.add_argument("--video_filename", type=str, help="Path to save a video to")
    parser.add_argument("--video_timesteps", type=int, default=10000, help="The number of timesteps to record")
    parser.add_argument("--model_class", type=str, default="PPO", choices=["PPO", "A2C", "SAC", "TD3", "DQN"], help="Model class to use")
    parser.add_argument("--num_frames", type=int, default=1, help="The number of frames")
    parser.add_argument("--grayscale", action=argparse.BooleanOptionalAction, default=False, help="Whether to use grayscale")
    parser.add_argument("--resize", type=int, help="Resize the image to reduce resolution")
    return parser.parse_args()

# Function to create an environment with optional gym wrappers
def make_gym_env():
    env = gym.make(args.env_name, render_mode=args.render_mode)
    if args.resize is not None:
        env = gym.wrappers.ResizeObservation(env, (args.resize, args.resize))
    if args.grayscale is True:
        env = gym.wrappers.GrayscaleObservation(env, keep_dim=True)
    return env

if __name__ == "__main__":
    # Parse the command line arguments
    args = parse_args()

    # Create the environment
    vec_env = DummyVecEnv([make_gym_env])
    if args.num_frames > 1:
        vec_env = VecFrameStack(vec_env, n_stack=args.num_frames)

    # Record the video starting at the first step - needs revision
    if args.video_filename is not None:
        vec_env = VecVideoRecorder(vec_env, f"./videos",
            record_video_trigger=lambda x: x == 0, video_length=args.video_timesteps,
            name_prefix=f"{args.video_filename}")

    # Get the model class from the global namespace
    model_class = globals()[args.model_class]  

    # Load the saved model
    model = model_class.load(args.load_model, env=vec_env)

    # Test the model
    obs = vec_env.reset()
    done = False
    #while not done:
    while True:
        action, _ = model.predict(obs)
        obs, rewards, done, info = vec_env.step(action)
        vec_env.render(args.render_mode)
    
    # Clean up
    vec_env.close()
