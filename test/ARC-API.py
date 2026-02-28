import requests
import tkinter as tk
from test.UI import GridVisualizer
import numpy as np
class ARCAPI:
    def __init__(self):
        self.headers = {
            "X-API-Key": "b1d6200a-0743-43c3-bd88-b7e848a363ec",
            "Content-Type": "application/json"
        }
        self.card_id = ""
        self.game_id = ""
        self.guild_id = ""


    def openScoreCard(self):
        url = "https://three.arcprize.org/api/scorecard/open"

        payload = {}

        response = requests.post(url, json=payload, headers=self.headers)
        return response.json()

    def closeScoreCard(self,card_id):
        url = "https://three.arcprize.org/api/scorecard/close"

        payload = { "card_id": card_id }

        response = requests.post(url, json=payload, headers=self.headers)
        return response.json()

    def retriveScore(self,card_id):
        url = "https://three.arcprize.org/api/scorecard/"+ card_id

        headers = {"X-API-Key": "b1d6200a-0743-43c3-bd88-b7e848a363ec"}

        response = requests.get(url, headers=headers)
        return response.json()

    def retriveGameScore(self,card_id,game_id):
        url = "https://three.arcprize.org/api/scorecard/"+ card_id +"/"+ game_id

        headers1 = {"X-API-Key": "b1d6200a-0743-43c3-bd88-b7e848a363ec"}

        response = requests.get(url, headers=headers1)
        return response.json()

    def resetGame(self,card_id,game_id):

        url = "https://three.arcprize.org/api/cmd/RESET"

        payload = {
        "game_id": game_id,
        "card_id": card_id
        }

        response = requests.post(url, json=payload, headers=self.headers)
        if "guid" in response:
            self.guild_id = response["guid"]
            print(f"DEBUG: Stored new GUID: {self.guild_id}")
        return response.json()
    
    def action1(self,game_id,guild_id,resoaning="π_left"):
        url = "https://three.arcprize.org/api/cmd/ACTION1"

        payload = {
        "game_id": game_id,
        "guid": guild_id,
        "reasoning": { "policy": resoaning }
        }

        response = requests.post(url, json=payload, headers=self.headers)
        return response.json()

    def action2(self,game_id,guild_id,resoaning="π_left"):
        url = "https://three.arcprize.org/api/cmd/ACTION2"

        payload = {
        "game_id": game_id,
        "guid": guild_id,
        "reasoning": { "policy": resoaning }
        }

        response = requests.post(url, json=payload, headers=self.headers)
        return response.json()

    def action3(self,game_id,guild_id,resoaning="π_left"):
        url = "https://three.arcprize.org/api/cmd/ACTION3"

        payload = {
        "game_id": game_id,
        "guid": guild_id,
        "reasoning": { "policy": resoaning }
        }

        response = requests.post(url, json=payload, headers=self.headers)
        return response.json()

    def action4(self,game_id,guild_id,resoaning="π_left"):
        
        url = "https://three.arcprize.org/api/cmd/ACTION4"

        payload = {
        "game_id": game_id,
        "guid": guild_id,
        "reasoning": { "policy": resoaning }
        }

        response = requests.post(url, json=payload, headers=self.headers)
        return response.json()

    def action5(self,game_id,guild_id,resoaning="π_left"):
        
        url = "https://three.arcprize.org/api/cmd/ACTION5"

        payload = {
        "game_id": game_id,
        "guid": guild_id,
        "reasoning": { "policy": resoaning }
        }

        response = requests.post(url, json=payload, headers=self.headers)
        return response.json()

    def action6(self,x,y,game_id,guild_id,resoaning="π_left"):
        
        url = "https://three.arcprize.org/api/cmd/ACTION6"

        payload = {
        "game_id": game_id,
        "guid": guild_id,
        "reasoning": { "policy": resoaning },
        "x": x,
        "y": y
        }

        response = requests.post(url, json=payload, headers=self.headers)
        return response.json()
    
    def action7(self,game_id,guild_id,resoaning="π_left"):
        
        url = "https://three.arcprize.org/api/cmd/ACTION7"

        payload = {
        "game_id": game_id,
        "guid": guild_id,
        "reasoning": { "policy": resoaning }
        }

        response = requests.post(url, json=payload, headers=self.headers)
        return response.json()

def test_api_workflow():
    api = ARCAPI()
    frames = []
    # --- STEP 1: OPEN SCORECARD ---
    print("Step 1: Opening Scorecard...")
    open_data = api.openScoreCard()
    card_id = open_data.get("card_id")
    
    if not card_id:
        print("Error: Could not obtain card_id. Check API Key.")
        return
    
    print(f"Captured Card ID: {card_id}")

    # --- STEP 2: GET GAME ID ---
    # We need a game_id to proceed. Let's get it from the scorecard.
    print("\nStep 2: Retrieving Scorecard to find a Game ID...")
    score_data = api.retriveScore(card_id=card_id)
    
    # Assuming 'games' is a list in the response. Adjust key if necessary.
    try:
        game_id = score_data['games'][0]['game_id'] 
    except (KeyError, IndexError):
        # Fallback: Use the manual ID you provided earlier if scorecard is empty
        game_id = "ls20-016295f7601e" 
    
    print(f"Using Game ID: {game_id}")

    # --- STEP 3: RESET GAME (To get GUID) ---
    print("\nStep 3: Resetting Game to capture GUID...")
    reset_response = api.resetGame(card_id=card_id, game_id=game_id)
    if reset_response.get('frames') is not None : frames.append(reset_response.get('frames'))
    #print(reset_response)
    print("Referance frames")
    
    # IMPORTANT: The 'guid' is now stored in api.guild_id inside the class
    if not api.guild_id:
        # If the class logic failed, try to grab it manually from the response here
        api.guild_id = reset_response.get("guid", "")
    
    if not api.guild_id:
        print("Error: Could not obtain GUID from Reset.")
        return
    
    print(f"Captured GUID: {api.guild_id}")

    # --- STEP 4: TEST ACTIONS ---
    # We will test Action 1 and Action 6 (the one with X, Y)
    print("\nStep 4: Testing Action 4...")
    a4_res = api.action4(game_id=game_id, guild_id=api.guild_id)
    if a4_res.get('frame') is not None : frames.append(a4_res.get('frame')) 
    #print(f"Action 4 Response: {a4_res.get('frame', 'not found any frames')}")
    #print(a4_res)
    print("Action 4 frames")

    print("\nStep 5: Testing Action 6 (Coordinates)...")
    a6_res = api.action6(x=0, y=0, game_id=game_id, guild_id=api.guild_id)
    if a6_res.get('frame') is not None : frames.append(a6_res.get('frame'))
    #print(f"Action 6 Response: {a6_res.get('frame', 'not found any frames')}")
    #print(a6_res)
    print("Action 6 frames")

    # --- STEP 6: CLOSE SCORECARD ---
    print("\nStep 6: Closing Scorecard...")
    close_res = api.closeScoreCard(card_id=card_id)
    print(f"Close Result: {close_res}")
    return frames

def get_2d_grids(data):
    """
    Recursively extracts 2D grids (list of lists of integers) 
    from any nested structure.
    
    Returns: A flat list where each element is a 2D grid.
    """
    grids = []

    def is_row(item):
        # A row must be a list of only integers
        return isinstance(item, list) and len(item) > 0 and all(isinstance(x, int) for x in item)

    def is_grid(item):
        # A grid must be a list of rows
        return isinstance(item, list) and len(item) > 0 and all(is_row(row) for row in item)

    # 1. Check if the current item itself is a 2D grid
    if is_grid(data):
        return [data]

    # 2. If it's a list, look inside each element
    if isinstance(data, list):
        for element in data:
            grids.extend(get_2d_grids(element))
            
    # 3. If it's a dictionary, look inside the values
    elif isinstance(data, dict):
        for value in data.values():
            grids.extend(get_2d_grids(value))

    return grids

    
if __name__ == "__main__":
    frames = test_api_workflow()
    frames = np.array(get_2d_grids(frames))
    print(frames.shape)

    app = GridVisualizer(frames,cell_size=8,grid_line=True)
    app.run()