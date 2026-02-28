# import arcengine
# import arc_agi
# from parser import get_objects
# from dsl import ACTION_MAP

# def run_mini_agent():
#     # 1. Initialize the Interactive Environment
#     arc = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE)
#     env = arc.make("ls20",save_recording=True) 
    
#     # reset() also returns a result object in ARC-AGI-3
#     obs_result = env.reset()
#     print("env.observation_space",obs_result.frame)
#     done = False
    
#     print("Environment Initialized. Starting exploration...")

#     while not done:
#         # 2. PERCEPTION: Use the image/grid data from the result object
#         # Note: Use obs_result.image (the grid) rather than .guid (the ID)
#         found_objects = get_objects(obs_result.frame)
        
#         # 3. LOGIC
#         choice = 0 
        
#         # 4. ACTION
#         actions_to_take = ACTION_MAP[choice](steps=1)
        
#         for action in actions_to_take:
#             # FIX 1: Don't call env.step(action) twice. 
#             # It advances the game state every time you call it.
#             obs_result = env.step(action)
            
#             # FIX 2: Access data via attributes, not unpacking.
#             # Based on your previous output, the result is an object.
#             reward = getattr(obs_result, 'reward', 0)
#             status = getattr(obs_result, 'state', "NOT_FINISHED")
            
#             # Update 'done' based on the state string in your JSON
#             done = status != "NOT_FINISHED"
            
#             if done:
#                 print(f"Game Over! Final Reward: {reward}")
#                 break

# if __name__ == "__main__":
#     run_mini_agent()





# main.py

import arc_agi
from train_loop import main_training_loop


def main():

    env = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE).make("ls20")

    main_training_loop(
        env,
        num_episodes=2000
    )


if __name__ == "__main__":
    main()