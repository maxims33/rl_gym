import gymnasium as gym
from stable_baselines3 import PPO

#env = gym.make("CartPole-v1", render_mode="human")
env = gym.make("CarRacing-v3", render_mode="human")

#model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./logs//cartpole")
model = PPO("CnnPolicy", env, verbose=1, tensorboard_log="./logs/carracing")

model.learn(total_timesteps=50000)
#model.save("./models/cartpole_model")
model.save("./models/carracing_model")

obs, info = env.reset()
while True:
    action, _ = model.predict(obs)
    obs, rewards, terminated, truncated, info = env.step(action)
    env.render()

