#TODO Gym wrappers
#TODO Atari wrappers?
import argparse
import gymnasium as gym
from stable_baselines3 import PPO, SAC, TD3, DQN, A2C
from ale_py import ALEInterface

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_timesteps", type=int, default=50000, help="Number of timesteps to train for")
    parser.add_argument("--env_name", type=str, default="CarRacing-v3", help="Name of the Gym environment")
    parser.add_argument("--save_model_prefix", type=str, default="unnamed", help="Save model with the given prefix")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"], help="Training or testing mode")
    parser.add_argument("--load_model", type=str, help="Path to a saved model to load")
    parser.add_argument("--policy", type=str, default="CnnPolicy", choices=["CnnPolicy", "MlpPolicy", "MultiInputPolicy", "CnnLstmPolicy", "MlpLstmPolicy", "CnnLnstmPolicy", "MlpLnstmPolicy"], help="Policy class to use")
    parser.add_argument("--model_class", type=str, default="PPO", choices=["PPO", "A2C", "SAC", "TD3", "DQN"], help="Model class to use")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    # Set render_mode based on training/testing mode
    render_mode = "human" if args.mode == "test" else "rgb_array"  
    env = gym.make(args.env_name, render_mode=render_mode) 

    # Gym wrappers
    #env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
    #env = gym.wrappers.ResizeObservation(env, (84, 84))
    #env = gym.wrappers.GrayScaleObservation(env)
    #env = gym.wrappers.FrameStack(env, 4)

    model_class = globals()[args.model_class]  # Get the model class from the global namespace

    model = None
    if args.load_model is not None:
        model = model_class.load(args.load_model, env=env)

    if args.mode == "train":
        # Training mode
        if model is None:
            model = model_class(args.policy, env, verbose=1, tensorboard_log=f"./logs/{args.env_name}")
        model.learn(total_timesteps=args.total_timesteps)
        model.save(f"./models/{args.save_model_prefix}_{args.model_class}_model")

    elif args.mode == "test":
        # Testing mode
        obs, info = env.reset()
        while True:
            action, _ = model.predict(obs)
            obs, rewards, terminated, truncated, info = env.step(action)
            env.render()

