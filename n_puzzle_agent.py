import time
import heapq
import random
import math
import csv
import sys
import argparse
from collections import deque, defaultdict


try:
    import pygame # type: ignore
except Exception:
    pygame = None


class NPuzzle:
    def __init__(self, board, N=None):

        self.board = tuple(board)
        self.N = N if N else int(math.sqrt(len(board)))
        self.goal = tuple(list(range(1, self.N*self.N)) + [0])

    def index(self, value):
        return self.board.index(value)

    def is_goal(self):
        return self.board == self.goal

    def blank_pos(self):
        idx = self.board.index(0)
        return divmod(idx, self.N)  

    def swap(self, i, j):
        b = list(self.board)
        b[i], b[j] = b[j], b[i]
        return NPuzzle(tuple(b), N=self.N)

    def successors(self):

        row, col = self.blank_pos()
        moves = []
        N = self.N
        idx0 = row * N + col
        if row > 0:
            idx2 = (row-1)*N + col
            moves.append(('up', self.swap(idx0, idx2)))
        if row < N-1:
            idx2 = (row+1)*N + col
            moves.append(('down', self.swap(idx0, idx2)))
        if col > 0:
            idx2 = row*N + (col-1)
            moves.append(('left', self.swap(idx0, idx2)))
        if col < N-1:
            idx2 = row*N + (col+1)
            moves.append(('right', self.swap(idx0, idx2)))
        return moves

    def pretty(self):
        s = ''
        for i in range(self.N):
            row = self.board[i*self.N:(i+1)*self.N]
            s += ' '.join(f'{x:2d}' for x in row) + '\n'
        return s

    def is_solvable(self):
        arr = [x for x in self.board if x != 0]
        inv = 0
        for i in range(len(arr)):
            for j in range(i+1, len(arr)):
                if arr[i] > arr[j]:
                    inv += 1
        if self.N % 2 == 1:
            return inv % 2 == 0
        else:

            row_blank_from_bottom = self.N - (self.board.index(0) // self.N)
            return (inv + row_blank_from_bottom) % 2 == 0

    @staticmethod
    def random_solvable(N=3):
        while True:
            lst = list(range(N*N))
            random.shuffle(lst)
            p = NPuzzle(lst, N=N)
            if p.is_solvable() and not p.is_goal():
                return p


def h_misplaced(puzzle: NPuzzle):

    return sum(1 for i, v in enumerate(puzzle.board) if v != 0 and v != puzzle.goal[i])

def h_manhattan(puzzle: NPuzzle):
    N = puzzle.N
    total = 0
    for idx, val in enumerate(puzzle.board):
        if val == 0:
            continue
        goal_idx = val - 1
        r1, c1 = divmod(idx, N)
        r2, c2 = divmod(goal_idx, N)
        total += abs(r1 - r2) + abs(c1 - c2)
    return total

def linear_conflict_for_line(line_vals, goal_positions):

    conflicts = 0
    L = len(line_vals)
    for i in range(L):
        for j in range(i+1, L):
            a = line_vals[i]
            b = line_vals[j]
            if a == 0 or b == 0: 
                continue

            if a in goal_positions and b in goal_positions:
                if goal_positions[a] > goal_positions[b]:
                    conflicts += 1
    return conflicts

def h_manhattan_linear_conflict(puzzle: NPuzzle):

    N = puzzle.N
    man = h_manhattan(puzzle)
    lc = 0

    for r in range(N):
        row_vals = [puzzle.board[r*N + c] for c in range(N)]

        goal_cols = {}
        for val in row_vals:
            if val == 0: continue
            goal_idx = val - 1
            gr, gc = divmod(goal_idx, N)
            if gr == r:
                goal_cols[val] = gc
        lc += linear_conflict_for_line(row_vals, goal_cols)

    for c in range(N):
        col_vals = [puzzle.board[r*N + c] for r in range(N)]
        goal_rows = {}
        for val in col_vals:
            if val == 0: continue
            goal_idx = val - 1
            gr, gc = divmod(goal_idx, N)
            if gc == c:
                goal_rows[val] = gr
        lc += linear_conflict_for_line(col_vals, goal_rows)
    return man + 2 * lc


HEURISTICS = {
    'h1_misplaced': h_misplaced,
    'h2_manhattan': h_manhattan,
    'h3_manhattan_lc': h_manhattan_linear_conflict
}


class Solver:
    def __init__(self, heuristic_fn, use_astar=True):
        self.h = heuristic_fn
        self.use_astar = use_astar

    def solve(self, puzzle: NPuzzle, max_nodes=200000):

        start_time = time.time()
        start = puzzle
        start_h = self.h(start)
        frontier = []

        counter = 0
        heapq.heappush(frontier, (start_h if not self.use_astar else start_h + 0, counter, start.board, 0, None, None))
        came_from = {start.board: (None, None)}  
        g_score = {start.board: 0}
        expanded = 0
        generated = 1
        closed = set()

        while frontier:
            priority, _, board_t, g, parent_board, action = heapq.heappop(frontier)
            if board_t in closed:
                continue
            current = NPuzzle(board_t, N=start.N)
            closed.add(board_t)
            expanded += 1

            if current.is_goal():
                # reconstruct path
                path_actions = []
                node = board_t
                while came_from[node][0] is not None:
                    node_parent, act = came_from[node]
                    path_actions.append(act)
                    node = node_parent
                path_actions.reverse()
                return {
                    'solution': path_actions,
                    'cost': len(path_actions),
                    'expanded': expanded,
                    'generated': generated,
                    'time': time.time() - start_time
                }

            for act, succ in current.successors():
                bsucc = succ.board
                tentative_g = g + 1
                generated += 1
                if bsucc in closed:
                    continue
                previous_g = g_score.get(bsucc, math.inf)
                if tentative_g < previous_g:
                    g_score[bsucc] = tentative_g
                    came_from[bsucc] = (current.board, act)
                    hval = self.h(succ)
                    f = hval + (tentative_g if self.use_astar else 0)
                    counter += 1
                    heapq.heappush(frontier, (f, counter, bsucc, tentative_g, current.board, act))
            if expanded > max_nodes:

                break

        return {
            'solution': None,
            'cost': None,
            'expanded': expanded,
            'generated': generated,
            'time': time.time() - start_time
        }


class ExperimentRunner:
    def __init__(self, N=3, num_instances=1000, seed=42):
        self.N = N
        self.num_instances = num_instances
        random.seed(seed)

    def generate_instances(self):
        instances = []
        while len(instances) < self.num_instances:
            p = NPuzzle.random_solvable(self.N)
            instances.append(p)
        return instances

    def run(self, instances=None, heuristics=None, algos=None, csv_out='results.csv', verbose=True):
        if instances is None:
            instances = self.generate_instances()
        if heuristics is None:
            heuristics = list(HEURISTICS.keys())
        if algos is None:
            algos = ['astar', 'greedy']

        fieldnames = ['instance_idx', 'N', 'algorithm', 'heuristic', 'time', 'cost', 'expanded', 'generated', 'solved']
        with open(csv_out, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i, inst in enumerate(instances):
                if verbose and i % 50 == 0:
                    print(f'Instancia {i}/{len(instances)}')
                for h_name in heuristics:
                    h_fn = HEURISTICS[h_name]
                    for algo in algos:
                        solver = Solver(h_fn, use_astar=(algo == 'astar'))
                        res = solver.solve(inst)
                        solved = 1 if res['solution'] is not None else 0
                        writer.writerow({
                            'instance_idx': i,
                            'N': self.N,
                            'algorithm': algo,
                            'heuristic': h_name,
                            'time': res['time'],
                            'cost': res['cost'] if res['cost'] is not None else '',
                            'expanded': res['expanded'],
                            'generated': res['generated'],
                            'solved': solved
                        })
        print('Experimento completado. Resultados guardados en', csv_out)

#en esto me ayudo el chatgpt que no se como hacer UI's
class PygameUI:
    def __init__(self, puzzle: NPuzzle, solver: Solver=None, tile_size=100):
        if pygame is None:
            raise RuntimeError("pygame no está instalado. Instale con `pip install pygame` para usar la UI.")
        self.puzzle = puzzle
        self.solver = solver
        self.tile_size = tile_size
        self.N = puzzle.N
        self.width = self.N * tile_size
        self.height = self.N * tile_size
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height+40))
        pygame.display.set_caption('Rompecabezas N - Eduardo Marin')
        self.font = pygame.font.SysFont(None, 36)
        self.running = True

    def draw(self):
        self.screen.fill((30,30,30))
        for r in range(self.N):
            for c in range(self.N):
                val = self.puzzle.board[r*self.N + c]
                rect = pygame.Rect(c*self.tile_size, r*self.tile_size, self.tile_size, self.tile_size)
                pygame.draw.rect(self.screen, (200,200,200), rect, border_radius=6)
                inner = rect.inflate(-6, -6)
                pygame.draw.rect(self.screen, (240,240,240), inner, border_radius=4)
                if val != 0:
                    text = self.font.render(str(val), True, (0,0,0))
                    txt_rect = text.get_rect(center=inner.center)
                    self.screen.blit(text, txt_rect)

        info = "Teclas: flechas mover | A ejecutar A* | G ejecutar Greedy | R aleatorio | Q salir"
        info_surf = self.font.render(info, True, (255,255,255))
        self.screen.blit(info_surf, (10, self.height+4))
        pygame.display.flip()

    def move_blank(self, direction):

        for act, succ in self.puzzle.successors():
            if act == direction:
                self.puzzle = succ
                return

    def run(self):
        clock = pygame.time.Clock()
        solution_path = None
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        self.running = False
                    elif event.key == pygame.K_r:
                        self.puzzle = NPuzzle.random_solvable(self.N)
                        solution_path = None
                    elif event.key == pygame.K_UP:
                        self.move_blank('up')
                    elif event.key == pygame.K_DOWN:
                        self.move_blank('down')
                    elif event.key == pygame.K_LEFT:
                        self.move_blank('left')
                    elif event.key == pygame.K_RIGHT:
                        self.move_blank('right')
                    elif event.key == pygame.K_a:
                        if self.solver is None:
                            self.solver = Solver(h_manhattan_linear_conflict, use_astar=True)
                        res = self.solver.solve(self.puzzle)
                        if res['solution']:
                            print('A* encontró solución de longitud', res['cost'], 'expandidos', res['expanded'])
                            solution_path = res['solution']
                        else:
                            print('A* no encontró solución')
                    elif event.key == pygame.K_g:
                        solver_g = Solver(h_manhattan, use_astar=False)
                        res = solver_g.solve(self.puzzle)
                        if res['solution']:
                            print('Greedy encontró solución de longitud', res['cost'], 'expandidos', res['expanded'])
                            solution_path = res['solution']
                        else:
                            print('Greedy no encontró solución')
            if solution_path:
                # animate solution one step per loop
                if solution_path:
                    act = solution_path.pop(0)
                    self.move_blank(act)
                    if not solution_path:
                        solution_path = None
                        print('Solución aplicada.')
            self.draw()
            clock.tick(6)
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description='N-Puzzle agent: experimentos y UI')
    parser.add_argument('--run-experiment', action='store_true', help='Ejecutar experimento (genera 1000 instancias y guarda CSV).')
    parser.add_argument('--num-instances', type=int, default=1000, help='Número de instancias (experimento).')
    parser.add_argument('--N', type=int, default=3, help='Tamaño N del rompecabezas (N x N).')
    parser.add_argument('--ui', action='store_true', help='Iniciar interfaz gráfica (pygame).')
    parser.add_argument('--csv', type=str, default='results.csv', help='Archivo CSV de salida para experimento.')
    args = parser.parse_args()

    if args.run_experiment:
        runner = ExperimentRunner(N=args.N, num_instances=args.num_instances)
        print('Generando instancias...')
        instances = runner.generate_instances()
        print('Corriendo experimento (esto puede tardar)...')
        runner.run(instances=instances, csv_out=args.csv)
        print('Experimento finalizado. Revisa', args.csv)
        return

    if args.ui:
        p = NPuzzle.random_solvable(args.N)
        ui = PygameUI(p, solver=Solver(h_manhattan_linear_conflict, use_astar=True))
        ui.run()
        return

    parser.print_help()

if __name__ == '__main__':
    main()
