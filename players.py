#Ben Bornebusch s1134580
#Beyzanur Kivir s1147793
from __future__ import annotations
from abc import abstractmethod
import numpy as np
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from heuristics import Heuristic
    from board import Board

'''
Implemnting GameTree so that the Algorithms can build a sufficiant tree, to be able to evaulate the diffrent game states
'''
class GameTree:
    def __init__(self, state, player, parent, move = None):
        self.state = state
        self.player = player
        self.parent = parent 
        self.children = []                  #a list of lists off all possible steps
        self.value = None                   #how good/bad a move is for the player (either Min or Max)
        self.move = move
        
    def add_child(self, child_node: GameTree):
        child_node.parent = self            #points to the parent so child "knows" it 
        self.children.append(child_node)
    
class PlayerController:
    """Abstract class defining a player
    """
    def __init__(self, player_id: int, game_n: int, heuristic: Heuristic) -> None:
        """
        Args:
            player_id (int): id of a player, can take values 1 or 2 (0 = empty)
            game_n (int): n in a row required to win
            heuristic (Heuristic): heuristic used by the player
        """
        self.player_id = player_id
        self.game_n = game_n
        self.heuristic = heuristic


    def get_eval_count(self) -> int:
        """
        Returns:
            int: The amount of times the heuristic was used to evaluate a board state
        """
        return self.heuristic.eval_count
    

    def __str__(self) -> str:
        """
        Returns:
            str: representation for representing the player on the board
        """
        if self.player_id == 1:
            return 'X'
        return 'O'
        

    @abstractmethod
    def make_move(self, board: Board) -> int:
        """Gets the column for the player to play in

        Args:
            board (Board): the current board

        Returns:
            int: column to play in
        """
        pass


class MinMaxPlayer(PlayerController):
    """Class for the minmax player using the minmax algorithm
    Inherits from Playercontroller
    """
    def __init__(self, player_id: int, game_n: int, depth: int, heuristic: Heuristic) -> None:
        """
        Args:
            player_id (int): id of a player, can take values 1 or 2 (0 = empty)
            game_n (int): n in a row required to win
            depth (int): the max search depth
            heuristic (Heuristic): heuristic used by the player
        """
        super().__init__(player_id, game_n, heuristic)
        self.depth: int = depth

    
    def make_move(self, board: Board) -> int:
        """Gets the column for the player to play in

        Args:
            board (Board): the current board

        Returns:
            int: column to play in
        """

        # TODO: implement minmax algortihm!
        # INT: use the functions on the 'board' object to produce a new board given a specific move
        # HINT: use the functions on the 'heuristic' object to produce evaluations for the different board states!
        

        def minimax(node, depth, maxing_player: bool):
            state = node.state.get_board_state()
            from app import winning  #imported to call winning(state, game_n); it is here to avoid a circular import 
            winner = winning(state, self.game_n)
            #basecase
            if depth == 0 or winner != 0: #if the position is teminal or the depth is 0
                value = self.heuristic.evaluate_board(self.player_id, node.state)
                node.value = value
                return node.value
            #recursive main loop
            if maxing_player:
                best_val = -np.inf
                for col in range(node.state.width):
                    if not node.state.is_valid(col): #skip any illegal move
                        continue
                    child_state = node.state.get_new_board(col, node.player) #creates new board after the x or o has been placed at position oif col
                    next_player = 1 if node.player == 2 else 2 #player id to identify later who is who  (player 1 (Max) starts so in this example the next player would be 2(Min))
                    child_node = GameTree(child_state, next_player, node, move=col) #creates new instance of the momentary state
                    node.add_child(child_node) #adding child to the existing game tree (or if first turn creating a new game tree)
                    val = minimax(child_node, depth-1, False)#recursive
                    
                    #if no value it would continue the for loop and skipping the next step
                    #its necessary cause we had quite often an error that you can not compare a variable with the type None
                    if val is None: 
                        continue
                    if val > best_val:
                        best_val = val

                if best_val == -np.inf:
                    node.value = self.heuristic.evaluate_board(self.player_id, node.state) #if no legal move found heuristic will evaluate the board 
                else:
                    node.value = int(best_val)
                return node.value

            else:
                best_val = np.inf
                for col in range(node.state.width):
                    if not node.state.is_valid(col): #skip any illegal move
                        continue
                    child_state = node.state.get_new_board(col, node.player) #creates new board after the x or o has been placed at position oif col
                    next_player = 1 if node.player == 2 else 2 #player id to identify later who is who  (player 1 starts)
                    child_node = GameTree(child_state, next_player, node, move=col)
                    node.add_child(child_node)

                    val = minimax(child_node, depth-1, True)#recursive
                    
                    #if no value it would continue the for loop and skipping the next step
                    #its necessary cause we had quite often an error that you can not compare a variable with the type None
                    if val is None:
                        continue
                    if val > best_val:
                        best_val = val

                if best_val == np.inf:
                    node.value = self.heuristic.evaluate_board(self.player_id, node.state) #if no legal move found heuristic will evaluate the board 
                else:
                    node.value = int(best_val)
                return node.value

        root = GameTree(board, self.player_id, None, move=None) #root nod with play_id needing to move
        minimax(root, self.depth, True) 

        #pick best child move for root
        #no move choosen yet, best_val is very small so any real evaluation will replace it
        best_move = None
        best_val = -np.inf
        for child in root.children: #iterates through children and the one with the highest score gets choosen 
            if child.value is None: #skip the children that were not evaluated 
                continue
            if child.value > best_val: #if evo was better than so far seen than take it as new 
                best_val = child.value
                best_move = child.move #store colum that produced that child

        return best_move #returns selected colum (the one with the highest evaluation)

    

class AlphaBetaPlayer(PlayerController):
    """Class for the minmax player using the minmax algorithm with alpha-beta pruning
    Inherits from Playercontroller
    """
    def __init__(self, player_id: int, game_n: int, depth: int, heuristic: Heuristic) -> None:
        """
        Args:
            player_id (int): id of a player, can take values 1 or 2 (0 = empty)
            game_n (int): n in a row required to win
            depth (int): the max search depth
            heuristic (Heuristic): heuristic used by the player
        """
        super().__init__(player_id, game_n, heuristic)
        self.depth: int = depth

        
    def make_move(self, board: Board) -> int:
        """Gets the column for the player to play in

        Args:
            board (Board): the current board

        Returns:
            int: column to play in
        """

        # TODO: implement minmax algorithm with alpha beta pruning!
        
        def alphabeta(node, depth, alpha, beta, maxing_player: bool):
            state = node.state.get_board_state()
            from app import winning
            winner = winning(state, self.game_n)

            #basecase
            if depth == 0 or winner != 0: #if the position is teminal or the depth is 0
                val = self.heuristic.evaluate_board(self.player_id, node.state)
                node.value = val
                return val
            #recursive main loop
            if maxing_player:
                value = -np.inf
                for col in range(node.state.width):
                    if not node.state.is_valid(col): #skip any illegal move
                        continue
                    child_state = node.state.get_new_board(col, node.player) #creates new board after the x or o has been placed at position oif col
                    next_player = 1 if node.player == 2 else 2 #player id to identify later who is who  (player 1 starts)
                    child = GameTree(child_state, next_player, node, move=col)
                    node.add_child(child)

                    v = alphabeta(child, depth - 1, alpha, beta, False)#recursive
                    value = max(value, v)
                    alpha = max(alpha, value)
                    if alpha >= beta: #pruning 
                        break  

                if value == -np.inf:  
                    node.value = self.heuristic.evaluate_board(self.player_id, node.state) #if no legal move found heuristic will evaluate the board 
                else:
                    node.value = int(value)
                return node.value
            else:
                value = np.inf
                for col in range(node.state.width):
                    if not node.state.is_valid(col): #skip illegal move
                        continue
                    child_state = node.state.get_new_board(col, node.player) #creates new board after the x or o has been placed at position oif col
                    next_player = 1 if node.player == 2 else 2 #player id to identify later who is who  (player 1 starts)
                    child = GameTree(child_state, next_player, node, move=col)
                    node.add_child(child)

                    v = alphabeta(child, depth - 1, alpha, beta, True)
                    value = min(value, v)
                    beta = min(beta, value)
                    if beta <= alpha: #pruning 
                        break 

                if value == np.inf: 
                    node.value = self.heuristic.evaluate_board(self.player_id, node.state) #if no legal move found heuristic will evaluate the board 
                else:
                    node.value = int(value)
                return node.value

        root = GameTree(board, self.player_id, None, move=None)
        alphabeta(root, self.depth, -np.inf, np.inf, True)

        #pick best child move for root
        #no move choosen yet, best_val is very small so any real evaluation will replace it
        best_move = None
        best_val = -np.inf
        for child in root.children: #iterates through children and the one with the highest score gets choosen 
            if child.value is None: #skip the children that were not evaluated 
                continue
            if child.value > best_val: #if evo was better than so far seen than take it as new 
                best_val = child.value
                best_move = child.move #store colum that produced that child

        return best_move #returns selected colum (the one with the highest evaluation)
    


class HumanPlayer(PlayerController):
    """Class for the human player
    Inherits from Playercontroller
    """
    def __init__(self, player_id: int, game_n: int, heuristic: Heuristic) -> None:
        """
        Args:
            player_id (int): id of a player, can take values 1 or 2 (0 = empty)
            game_n (int): n in a row required to win
            heuristic (Heuristic): heuristic used by the player
        """
        super().__init__(player_id, game_n, heuristic)

    
    def make_move(self, board: Board) -> int:
        """Gets the column for the player to play in

        Args:
            board (Board): the current board

        Returns:
            int: column to play in
        """
        print(board)

        if self.heuristic is not None:
            print(f'Heuristic {self.heuristic} calculated the best move is:', end=' ')
            print(self.heuristic.get_best_action(self.player_id, board) + 1, end='\n\n')

        col: int = self.ask_input(board)

        print(f'Selected column: {col}')
        return col - 1
    

    def ask_input(self, board: Board) -> int:
        """Gets the input from the user

        Args:
            board (Board): the current board

        Returns:
            int: column to play in
        """
        try:
            col: int = int(input(f'Player {self}\nWhich column would you like to play in?\n'))
            assert 0 < col <= board.width
            assert board.is_valid(col - 1)
            return col
        except ValueError: # If the input can't be converted to an integer
            print('Please enter a number that corresponds to a column.', end='\n\n')
            return self.ask_input(board)
        except AssertionError: # If the input matches a full or non-existing column
            print('Please enter a valid column.\nThis column is either full or doesn\'t exist!', end='\n\n')
            return self.ask_input(board)
        