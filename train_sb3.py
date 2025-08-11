#TODO Paramertize resolution - separate width and height
#TODO Atari wrappers?
#TODO Implementing EvalCallback
import argparse
import random
import os
import gymnasium as gym
from stable_baselines3 import PPO, SAC, TD3, DQN, A2C
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecFrameStack, VecVideoRecorder, DummyVecEnv, SubprocVecEnv #, VecTransposeImage
from ale_py import ALEInterface

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_timesteps", type=int, default=50000, help="Number of timesteps to train for")
    parser.add_argument("--env_name", type=str, default="CarRacing-v3", help="Name of the Gym environment")
    parser.add_argument("--save_model_prefix", type=str, default="unnamed", help="Save model with the given prefix")
    parser.add_argument("--render_mode", type=str, default="rgb_array", choices=["human", "rgb_array"], help="The render mode")
    parser.add_argument("--load_model", type=str, help="Path to save or load the model")
    parser.add_argument("--video_filename", type=str, help="Path to save a video to")
    parser.add_argument("--video_timesteps", type=int, default=10000, help="The number of timesteps to record")
    parser.add_argument("--policy", type=str, default="CnnPolicy", choices=["CnnPolicy", "MlpPolicy", "MultiInputPolicy", "CnnLstmPolicy", "MlpLstmPolicy", "CnnLnstmPolicy", "MlpLnstmPolicy"], help="Policy class to use")
    parser.add_argument("--model_class", type=str, default="PPO", choices=["PPO", "A2C", "SAC", "TD3", "DQN"], help="Model class to use")
    parser.add_argument("--num_envs", type=int, default=1, help="The number of environments")
    parser.add_argument("--num_frames", type=int, default=1, help="The number of frames")
    parser.add_argument("--grayscale", action=argparse.BooleanOptionalAction, default=False, help="Whether to use grayscale")
    parser.add_argument("--resize", type=int, help="Resize the image to reduce resolution")
    parser.add_argument("--use_subproc", action=argparse.BooleanOptionalAction, default=False, help="Whether to resize the image to reduce resolution")
    parser.add_argument("--seed", type=int, help="Seed the environment")
    parser.add_argument("--buffer_size", type=int, help="Buffer size")
    return parser.parse_args()

def make_gym_env():
    env = gym.make(args.env_name, render_mode=args.render_mode)
    #CarRacing specific
    #env = gym.make(args.env_name, render_mode=args.render_mode, lap_complete_percent=0.95, continuous=False) #Not working due to action space issue
    
    env = gym.wrappers.RecordEpisodeStatistics(env)
    
    # Note that changing the observation space requires the test script to also apply the same changes to the environment
    if args.resize is not None:
        env = gym.wrappers.ResizeObservation(env, (args.resize, args.resize))
    if args.grayscale is True:
        env = gym.wrappers.GrayscaleObservation(env, keep_dim=True) 

    return env

if __name__ == "__main__":
    args = parse_args()

     # Handle seed for reproducability
    if args.seed is not None:
        seed = args.seed
    else:
        seed = random.randint(0, 9e8)

    # Write args to a file
    os.makedirs("./args", exist_ok=True) # First ensure the directory exists
    with open(f"./args/{args.save_model_prefix}.txt", "a") as f: # Appending to file
        f.write("Training Parameters:\n")
        for arg in vars(args):
            f.write(f"Argument: {arg}: {getattr(args, arg)}\n")
            print(f"Argument: {arg}: {getattr(args, arg)}")
        f.write(f"Using seed: {seed}\n\n")
        print(f"Using seed: {seed}")

    set_random_seed(seed)
    if args.use_subproc is False:
        vec_env = DummyVecEnv([lambda: make_gym_env() for i in range(args.num_envs)])
    else:
        vec_env = SubprocVecEnv([lambda: make_gym_env() for i in range(args.num_envs)])
    vec_env.seed(seed)

    if args.num_frames > 1:
        vec_env = VecFrameStack(vec_env, n_stack=args.num_frames)

    # Record the video starting at the first step - needs revision
    if args.video_filename is not None:
        vec_env = VecVideoRecorder(vec_env, f"./videos",
                       record_video_trigger=lambda x: x == 0, video_length=args.video_timesteps,
                       name_prefix=f"{args.video_filename}")

    print(f"Observation space: {vec_env.observation_space}")

    model_class = globals()[args.model_class]  # Get the model class from the global namespace

    model = None
    # Load a model if model's filename has been provided
    if args.load_model is not None:
        model = model_class.load(args.load_model, env=vec_env)

    # Training mode - Create new model if not loaded existing model
    if model is None:
        kwargs = {}
        if args.buffer_size is not None:
            kwargs['buffer_size'] = args.buffer_size
        model = model_class(args.policy, vec_env, verbose=1, tensorboard_log=f"./logs/{args.env_name}", device="cuda", **kwargs)
    # Train the mode
    model.learn(total_timesteps=args.total_timesteps, progress_bar=True)
    # Save trained model
    model.save(f"./models/{args.save_model_prefix}_{args.model_class}_model")
    vec_env.close()
