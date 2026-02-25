import copy
import heapq

class State:
    """
    Class to represent a state on grid-based pathfinding problems. The class contains two static variables:
    map_width and map_height containing the width and height of the map. Although these variables are properties
    of the map and not of the state, they are used to compute the hash value of the state, which is used
    in the CLOSED list. 

    Each state has the values of x, y, g, h, and cost. The cost is used as the criterion for sorting the nodes
    in the OPEN list. 
    """
    map_width = 0
    map_height = 0
    
    def __init__(self, x, y):
        """
        Constructor - requires the values of x and y of the state. All the other variables are
        initialized with the value of 0.
        """
        self._x = x
        self._y = y
        self._g = 0
        self._cost = 0
        self._parent = None
        
    def __repr__(self):
        """
        This method is invoked when we call a print instruction with a state. It will print [x, y],
        where x and y are the coordinates of the state on the map. 
        """
        state_str = "[" + str(self._x) + ", " + str(self._y) + "]"
        return state_str
    
    def __lt__(self, other):
        """
        Less-than operator; used to sort the nodes in the OPEN list
        """
        return self._cost < other._cost
    
    def __hash__(self):
        """
        Given a state (x, y), this method returns the value of x * map_width + y. This is a perfect 
        hash function for the problem (i.e., no two states will have the same hash value). This function
        is used to implement the CLOSED list of the algorithms. 
        """
        return hash((self._y * State.map_width + self._x, self._g))
    
    def __eq__(self, other):
        """
        Method that is invoked if we use the operator == for states. It returns True if self and other
        represent the same state; it returns False otherwise. 
        """
        return self._x == other._x and self._y == other._y and self._g == other._g

    def is_goal(self, goal):
        return self._x == goal._x and self._y == goal._y

    def get_x(self):
        """
        Returns the x coordinate of the state
        """
        return self._x
    
    def get_y(self):
        """
        Returns the y coordinate of the state
        """
        return self._y
    
    def get_g(self):
        """
        Returns the g-value of the state
        """
        return self._g
        
    def set_g(self, g):
        """
        Sets the g-value of the state
        """
        self._g = g

    def get_cost(self):
        """
        Returns the cost of a state; the cost is determined by the search algorithm
        """
        return self._cost
    
    def set_cost(self, cost):
        """
        Sets the cost of the state; the cost is determined by the search algorithm 
        """
        self._cost = cost

    def set_parent(self, parent):
        """
        Defines the parent of a node in the A* search
        """
        self._parent = parent

    def get_parent(self):
        """
        Returns the parent of a node in the A* search
        """
        return self._parent

    def get_heuristic(self, target_state):
        """
        Returns the Manhattan distance heuristic between the state and the target state.
        """
        dist_x = abs(self.get_x() - target_state.get_x())
        dist_y = abs(self.get_y() - target_state.get_y())

        return dist_x + dist_y
    

class CBSState:
        
    def __init__(self, map, starts, goals):
        """
        Constructor of the CBS state. Initializes cost, constraints, maps, start and goal locations, 
        number of agents, and the solution paths.
        """
        self._cost = 0
        self._constraints = {}
        self._map = map
        self._starts = starts
        self._goals = goals
        self._k = len(starts)

        # One dictionary of constraints for each agent
        for i in range(0, self._k):
            self._constraints[i] = {}

        self._paths = {}

    def compute_cost(self):
        """
        Computes the cost of a CBS state. Assumes the sum of the cost of the paths as the objective function.
        """
        self._cost = 0
        self._paths = {}

        astar = AStar(self._map)

        for i in range(self._k):
            start = State(self._starts[i].get_x(), self._starts[i].get_y())
            goal  = State(self._goals[i].get_x(), self._goals[i].get_y())

            cost, path = astar.search(start, goal, self._constraints[i])

            # IMPORTANT: If low-level A* fails, this CBS node is invalid (dead-end)
            if cost == -1 or path is None:
                self._cost = float("inf")
                self._paths = {}
                return

            self._paths[i] = path
            self._cost += cost
    
    def is_solution(self):
        """
        Verifies whether a CBS state is a solution. If it isn't, it returns False and a tuple with 
        the conflicting state and time step; returns True, None otherwise. 
        """
        if not self._paths:
            return False, None  # compute_cost should be called first

        # find how long we need to simulate (longest path length)
        max_time = 0
        for i in range(self._k):
            max_time = max(max_time, len(self._paths[i]))

        for t in range(max_time):
            occupied = {}  # (x,y) -> agent id

            for i in range(self._k):
                path = self._paths[i]

                if t < len(path):
                    s = path[t]
                else:
                    s = path[-1]

                key = (s.get_x(), s.get_y())

                if key in occupied:
                    conflict_state = State(key[0], key[1])
                    conflict_state.set_g(t)
                    return False, (conflict_state, t)

                occupied[key] = i

        return True, None

    def successors(self):
        """
        Generates the two children of a CBS state that doesn't represent a solution.
        """
        sol, conflict = self.is_solution()
        if sol:
            return []

        conflict_state, conflict_time = conflict
        cx, cy = conflict_state.get_x(), conflict_state.get_y()

        # find two agents that are in the conflicting cell at the conflicting time
        agents_in_conflict = []
        for i in range(self._k):
            path = self._paths[i]

            if conflict_time < len(path):
                s = path[conflict_time]
            else:
                s = path[-1]

            if s.get_x() == cx and s.get_y() == cy:
                agents_in_conflict.append(i)

        a1 = agents_in_conflict[0]
        a2 = agents_in_conflict[1]

        children = []

        # child 1: constrain a1
        c1 = CBSState(self._map, self._starts, self._goals)
        c1._constraints = copy.deepcopy(self._constraints)
        c1.set_constraint(conflict_state, conflict_time, a1)
        c1.compute_cost()
        children.append(c1)

        # child 2: constrain a2
        c2 = CBSState(self._map, self._starts, self._goals)
        c2._constraints = copy.deepcopy(self._constraints)
        c2.set_constraint(conflict_state, conflict_time, a2)
        c2.compute_cost()
        children.append(c2)

        return children

    def set_constraint(self, conflict_state, conflict_time, agent):
        """
        Sets a constraint for agent in conflict_state and conflict_time
        """
        if (conflict_state.get_x(), conflict_state.get_y()) not in self._constraints[agent]:
            self._constraints[agent][(conflict_state.get_x(), conflict_state.get_y())] = set()
        
        self._constraints[agent][(conflict_state.get_x(), conflict_state.get_y())].add(conflict_time)

    def __lt__(self, other):
        """
        Less-than operator; used to sort the nodes in the OPEN list
        """
        return self._cost < other._cost
    
    def get_cost(self):
        """
        Returns the cost of a state
        """
        return self._cost
    
    def set_cost(self, cost):
        """
        Sets the cost of the state
        """
        self._cost = cost

class CBS():
    def search(self, start):
        """
        Performs CBS search for the problem defined in start.
        """
        # root needs paths + cost computed first
        start.compute_cost()

        OPEN = []
        heapq.heappush(OPEN, start)

        while len(OPEN) > 0:
            node = heapq.heappop(OPEN)

            sol, _ = node.is_solution()
            if sol:
                return node._paths, node._cost

            for child in node.successors():
                heapq.heappush(OPEN, child)

        return None, None
        
class AStar():

    def __init__(self, gridded_map):
        """
        Constructor of A*. Creates the datastructures OPEN and CLOSED.
        """
        self.map = gridded_map
        self.OPEN = []
        self.CLOSED = {}
    
    def compute_cost(self, state):
        """
        Computes the f-value of nodes in the A* search
        """
        state.set_cost(state.get_g() + state.get_heuristic(self.goal))

    def _recover_path(self, node):
        """
        Recovers the solution path A* finds. 
        """
        path = []
        while node.get_parent() is not None:
            path.append(node)
            node = node.get_parent()
        path.append(node)
        return path[::-1]

    def search(self, start, goal, constraints=None):
        """
        A* Algorithm: receives a start state and a goal state as input. It returns the
        cost of a path between start and goal and the number of nodes expanded.

        If a solution isn't found, it returns -1 for the cost.
        """
        self.start = start
        self.goal = goal

        self.compute_cost(self.start)
        
        self.OPEN.clear()
        self.CLOSED.clear()
        
        heapq.heappush(self.OPEN, self.start)
        self.CLOSED[start.__hash__()] = self.start
        while len(self.OPEN) > 0:
            node = heapq.heappop(self.OPEN)

            if node.is_goal(self.goal):
                return node.get_g(), self._recover_path(node)

            children = self.map.successors(node, constraints)

            for child in children:
                hash_value = child.__hash__()
                self.compute_cost(child)
                child.set_parent(node)
                
                if hash_value not in self.CLOSED:
                    heapq.heappush(self.OPEN, child)
                    self.CLOSED[hash_value] = child

                if hash_value in self.CLOSED and self.CLOSED[hash_value].get_g() > child.get_g():
                    heapq.heappush(self.OPEN, child)
                    self.CLOSED[hash_value] = child
        return -1, None
    