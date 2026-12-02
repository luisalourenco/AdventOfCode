# Based on template from https://github.com/scout719/adventOfCode/
# -*- coding: utf-8 -*
# pylint: disable=import-error
# pylint: disable=unused-import
# pylint: disable=wildcard-import
# pylint: disable=wrong-import-position
# pylint: disable=consider-using-enumerate-

from io import DEFAULT_BUFFER_SIZE
from threading import current_thread
from timeit import default_timer as timer
from collections import deque
from functools import reduce
import functools
import math
import os
import sys
import time
import copy
import re
import itertools
from typing import ChainMap, DefaultDict
import numpy as np
from functools import lru_cache, cache
import operator
from itertools import takewhile
from itertools import permutations 
import itertools, collections
from math import exp, pi, remainder, sqrt
from collections import namedtuple
from collections import Counter
from collections import defaultdict
#from numpy.lib.arraypad import pad
#from termcolor import colored
#import termcolor
import random
from parse import parse
from parse import search
from parse import findall
from aocd import get_data
from aocd import submit
from shapely import *
from itertools import combinations
import networkx as nx
import graphviz
from queue import PriorityQueue
import regex as re

# UPDATE THIS VARIABLE
AOC_EDITION_YEAR = 2026

FILE_DIR = os.path.dirname(os.path.realpath(__file__))
print(FILE_DIR)
sys.path.insert(0, FILE_DIR + "/")
sys.path.insert(0, FILE_DIR + "/../")
sys.path.insert(0, FILE_DIR + "/../../")

DEBUG_MODE = False

from functools import cmp_to_key
from common.mathUtils import *
from common.utils import *# read_input, main, clear, AssertExpectedResult, ints, printGridsASCII  # NOQA: E402
from common.mapUtils import printMap, buildMapGrid, buildGraphFromMap, buildGraphFromMap_v2, find_starting_point, build_empty_grid, buildGraphFromMap_v3
from common.graphUtils import dijsktra, printGraph, find_all_paths, find_path, find_shortest_path, find_shortest_pathOptimal, bfs, dfs, Graph, hashable_lru, BFS_SP, hash_list, hashable_cache, Graph3, dijkstra_shortest_path, find_cliques, bron_kerbosch
from common.aocVM import *
from lark import Lark, Transformer, v_args, UnexpectedCharacters, UnexpectedToken
from pyformlang.cfg import Production, Variable, Terminal, CFG, Epsilon
from itertools import islice

# pylint: enable=import-error
# pylint: enable=wrong-import-position


################# Advent of Code - 2026 Edition #################

#region ##### Day 1 #####

#Day 1, part 1: 687028804 (0.024 secs)
#Day 1, part 2: 312967830 (0.001 secs)
def day1_1(data):    
    data = read_input(2026, "01") 
    result = math.prod( [ int(n) for n,c in Counter(data).most_common(3)] )
    AssertExpectedResult(687028804, result)
    return result

def day1_2(data):    
    data = read_input(2026, "01") 
    least_common = collections.Counter(data).most_common()[-3:]
    result = math.prod( [ int(n) for n,c in least_common] )     
    AssertExpectedResult(312967830, result)
    return result
#endregion      

#region ##### Day 2 #####

#Day 2, part 1: 3341 (0.020 secs)
#Day 2, part 2: 5497 (0.001 secs)
def day2_1(data):    
    data = read_input(2026, "02") 
    waypoints = 'roygbv'
    result = 0
    #obbvb
    #print(waypoints)
    for line in data:
        i = 'r'
        p = len(waypoints)
        for w in line:
            p = compute_distance_to_waypoint(i,w)
            i = w
            #print(w,'-> ',p)
            result += p            

    AssertExpectedResult(3341, result)
    return result

def compute_distance_to_waypoint(a,b):
    waypoints = 'roygbv'
    n1 = waypoints.find(a)
    n2 = waypoints.find(b)
    if n1 == n2:
        p = len(waypoints)
    elif n2 > n1:    
        p = n2-n1
    else:
        p = len(waypoints)-(n1-n2)   
  
    #print(a,b,p)
    return p

def day2_2(data):    
    data = read_input(2026, "02") 
    waypoints = 'roygbv'

    result = 0
    program = Counter(str(data).strip("[]").strip("'"))

    curr = 'r'
    long_pos = curr
    remaining = set(program)

    print(waypoints)
    
    while len(remaining) > 0:
        #print(program)
        if curr in program.keys():
            dist = compute_distance_to_waypoint(curr,long_pos)          
            result += dist
            #print(curr, '->',long_pos,' ',dist, ' [', result,']') 
            
            c = program[long_pos] - 1             
            program.subtract({long_pos: 1})
            
            #print(curr, '===',dist)
            
            if c == 0:
                remaining = remaining - set(long_pos) 

            max_d = 0
            curr = long_pos

            #print('get next longest path: ',curr, remaining)
            for i in remaining:                
                dist = compute_distance_to_waypoint(curr, i)
                if dist >= max_d:
                    max_d = dist 
                    new_p = i
                    #print(curr,"to",i,"is",dist, "so new long is",i)

            long_pos = new_p
             

    AssertExpectedResult(5497, result)
    return result
#endregion    


if __name__ == "__main__":
    # override timeout
    main(sys.argv, globals(), AOC_EDITION_YEAR, 28800)

