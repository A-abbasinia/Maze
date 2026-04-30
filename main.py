import pygame
import random
import sys
import time


# MAZE DEFINITION

maze = [
    [2, 0, 0, 1],
    [1, 0, 0, 0],
    [1, 1, 0, 3]
]

ROWS = len(maze)
COLS = len(maze[0])
CELL = 80

# Colors
COLOR_EMPTY = (230, 230, 230)
COLOR_WALL = (50, 50, 50)
COLOR_START = (0, 180, 0)
COLOR_GOAL = (220, 0, 0)
COLOR_AGENT = (40, 130, 255)
COLOR_WEAK_PATH = (200, 200, 255)


# Q-LEARNING


actions = ["UP", "DOWN", "LEFT", "RIGHT"]

# find start
for r in range(ROWS):
    for c in range(COLS):
        if maze[r][c] == 2:
            start_state = (r, c)

def valid(r,c):
    if r<0 or r>=ROWS or c<0 or c>=COLS: return False
    if maze[r][c] == 1: return False
    return True

def move(state, action):
    r,c = state
    if action=="UP": r2,c2 = r-1,c
    elif action=="DOWN": r2,c2 = r+1,c
    elif action=="LEFT": r2,c2 = r,c-1
    elif action=="RIGHT": r2,c2 = r,c+1

    if valid(r2,c2): return (r2,c2)
    return state

def reward_of(state):
    if maze[state[0]][state[1]] == 3:
        return 10
    return -1

def step(state, action):
    new = move(state, action)
    r = reward_of(new)
    done = (maze[new[0]][new[1]] == 3)
    return new, r, done

# build Q-table
Q = { (r,c):{a:0 for a in actions} for r in range(ROWS) for c in range(COLS)
      if maze[r][c] != 1 }

alpha = 0.1
gamma = 0.9
epsilon = 1.0
eps_min = 0.05
eps_decay = 0.995

def choose_action(state):
    if random.random() < epsilon:
        return random.choice(actions)
    return max(Q[state], key=Q[state].get)

def greedy(state):
    return max(Q[state], key=Q[state].get)

def update_Q(s,a,r,s2):
    best = max(Q[s2].values())
    Q[s][a] += alpha * ((r + gamma*best) - Q[s][a])

# PYGAME VISUALIZATION


pygame.init()
screen = pygame.display.set_mode((COLS*CELL, ROWS*CELL))
pygame.display.set_caption("Training... RL Agent Learning Live!")
clock = pygame.time.Clock()

def render(state, trail=None, speed=5):
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

    # draw maze
    for r in range(ROWS):
        for c in range(COLS):
            cell = maze[r][c]
            rect = pygame.Rect(c*CELL, r*CELL, CELL, CELL)

            if cell == 1: color = COLOR_WALL
            elif cell == 2: color = COLOR_START
            elif cell == 3: color = COLOR_GOAL
            else: color = COLOR_EMPTY

            pygame.draw.rect(screen, color, rect)

    # draw trail (optional)
    if trail:
        for (tr,tc) in trail:
            rect = pygame.Rect(tc*CELL, tr*CELL, CELL, CELL)
            pygame.draw.rect(screen, COLOR_WEAK_PATH, rect)

    # draw agent
    ar, ac = state
    rect = pygame.Rect(ac*CELL, ar*CELL, CELL, CELL)
    pygame.draw.rect(screen, COLOR_AGENT, rect)

    pygame.display.flip()
    clock.tick(speed)


# TRAINING WITH LIVE VISUALIZATION


def train_with_visual(total_episodes=500, show_every=20):
    global epsilon

    for ep in range(1, total_episodes+1):
        state = start_state
        done = False
        trail = []

        show_this_episode = (ep == 1) or (ep == total_episodes) or (ep % show_every == 0)

        while not done:
            action = choose_action(state)
            new, r, done = step(state, action)

            update_Q(state, action, r, new)
            state = new
            trail.append(state)

            if show_this_episode:
                render(state, trail, speed=7)

        if epsilon > eps_min:
            epsilon *= eps_decay

    print("Training done!")


# RUN TRAINING + THEN FINAL GREEDY RUN


def run_final():
    state = start_state
    done = False
    trail = []

    while not done:
        action = greedy(state)
        new, r, done = step(state, action)
        state = new
        trail.append(state)
        render(state, trail, speed=8)


# MAIN


if __name__ == "__main__":
    train_with_visual(total_episodes=400, show_every=20)
    time.sleep(0.5)
    run_final()