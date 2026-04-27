import numpy as np

class Connect4Engine:
    def __init__(self):
        self.current_position = 0
        self.mask = 0
        self.moves = 0

    def can_play(self, col):
        return (self.mask & (1 << (col * 7 + 5))) == 0

    def play(self, col):
        move_bit = self.mask + (1 << (col * 7))
        self.current_position ^= self.mask
        self.mask |= move_bit
        self.moves += 1

    def check_win(self, position):
        m = position & (position >> 1)
        if m & (m >> 2): return True
        m = position & (position >> 7)
        if m & (m >> 14): return True
        m = position & (position >> 8)
        if m & (m >> 16): return True
        m = position & (position >> 6)
        if m & (m >> 12): return True
        return False

    def get_board_array(self):
        board = np.zeros((7, 6), dtype=int)
        p1_mask = self.current_position if self.moves % 2 == 0 else (self.current_position ^ self.mask)
        p2_mask = self.mask ^ p1_mask
        for col in range(7):
            for row in range(6):
                bit = 1 << (col * 7 + row)
                if p1_mask & bit: board[col, row] = 1
                elif p2_mask & bit: board[col, row] = 2
        return board

    def negamax(self, position, mask, alpha, beta, depth):
        if self.check_win(position ^ mask): return -(42 - self.moves)
        if self.moves == 42: return 0
        if depth == 0: return 0

        for col in [3, 2, 4, 1, 5, 0, 6]: # WeakC4 Center-Ordering
            if (mask & (1 << (col * 7 + 5))) == 0:
                next_pos = position ^ mask
                next_mask = mask | (mask + (1 << (col * 7)))
                self.moves += 1
                score = -self.negamax(next_pos, next_mask, -beta, -alpha, depth - 1)
                self.moves -= 1
                if score >= beta: return score
                if score > alpha: alpha = score
        return alpha

    def get_strategic_scores(self, depth=8):
        scores = [-99] * 7
        for col in range(7):
            if self.can_play(col):
                move_bit = self.mask + (1 << (col * 7))
                if self.check_win(self.current_position | move_bit):
                    scores[col] = 42
                    continue
                next_pos = self.current_position ^ self.mask
                next_mask = self.mask | (self.mask + (1 << (col * 7)))
                self.moves += 1
                scores[col] = -self.negamax(next_pos, next_mask, -1000, 1000, depth)
                self.moves -= 1
        return scores