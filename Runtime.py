#Ben Bornebusch s1134580
#Beyzanur Kivir s1147793
import time
from statistics import mean

from board import Board
from heuristics import SimpleHeuristic
from players import MinMaxPlayer, AlphaBetaPlayer

'''
This function is for the testing of our MiniMax and AlphaBeta adaption on runtime/evaluation-counter.
To show difference in efficiency of the two algorithms 
'''

def time_single_move(player_type, player_id, game_n, width, height, depth, trials: int = 5):
    #eventhough time alone might not be a sufficient method including it might give some deeper understanding
    #the main focus is on the evaluations 
    
    times= []
    evals= []
    
    for _ in range(trials): # more trials are more generalizable than to only compare them with one for each
        board = Board(width, height)
        heuristic = SimpleHeuristic(game_n)
        player = player_type(player_id, game_n, depth, heuristic) # creating player 
        t0 = time.perf_counter()
        _ = player.make_move(board) # process of playing (either MiniMax or AlphaBeta)
        t1 = time.perf_counter()
        times.append(t1 - t0) #appending to later calculate the mean + calculating difference in time 
        evals.append(player.get_eval_count()) 
    return mean(times), int(mean(evals))

def run_benchmarks(game_ns, sizes, depths, trials: int = 5):
    for game_n in game_ns: # different n's to win the game
        for (w,h) in sizes: # diffrent width and hight of the board
            for depth in depths: # different depths for the algorithms 
                minimmax_time, minimax_eval = time_single_move(MinMaxPlayer, 1, game_n, w, h, depth, trials)
                alphabeta_time, alphabeta_eval = time_single_move(AlphaBetaPlayer, 1, game_n, w, h, depth, trials)
                # creating an overfew of the test results
                print(f"game_n={game_n} {w}x{h} depth={depth} | MinMax: {minimmax_time:.4f}s {minimax_eval} evals | AlphaBeta: {alphabeta_time:.4f}s {alphabeta_eval} evals")

if __name__ == "__main__":
    game_ns = [2, 3, 4] 
    sizes = [(7,6), (8,7)]
    depths = [2, 4, 6]  
    run_benchmarks(game_ns, sizes, depths, trials=5)