import os
import numpy as np
import torch

from c4.connect4 import Connect4BitBoard
from mcts import MCTS, MCTSNode
from model import ResNet
from game import Outcome

def load_select(model, optimizer, path):
    if os.path.exists(path):
        checkpoint = torch.load(path, map_location=torch.device('cpu'))
        if model:
            model.load_state_dict(checkpoint['model'])
        if optimizer:
            optimizer.load_state_dict(checkpoint['optimizer'])
        return checkpoint['iteration']
    else:
        return 0

if __name__ == "__main__":
    device = torch.device('cpu')
    game = Connect4BitBoard()
    model1_path = './c4/models/200.pt'
    model2_path = './c4/models/100.pt'

    model_1 = ResNet(input_channels=2, n_blocks=8, n_channels=64, value_layers=32, n_actions=7, board_size=6*7)
    model_1.to(device)
    load_select(model_1, None, model1_path)
    mcts_1 = MCTS(MCTSNode(game.copy(), 1), 0.01, False)

    model_2 = ResNet(input_channels=2, n_blocks=8, n_channels=64, value_layers=32, n_actions=7, board_size=6*7)
    model_2.to(device)
    load_select(model_2, None, model2_path)
    mcts_2 = MCTS(MCTSNode(game.copy(), 1), 0.01, False)

    while game.outcome is None:
        game.print_board()
        print()

        for _ in range(300):
            mcts_1.iteration(model_1, torch.device('cpu'))
            mcts_2.iteration(model_2, torch.device('cpu'))

        children_1 = mcts_1.root.children.keys()
        children_2 = mcts_2.root.children.keys()
        for child in children_1:
            print(f'{child}: {mcts_1.root.children[child].visits}', end=' ')
        print('')
        #for child in children_2:
        #    print(f'{child}: {mcts_2.root.children[child].visits}')

        action = input('enter action: ')
        action = int(action)

        game.step(action)
        mcts_1.input_move(action)
        mcts_2.input_move(action)

    print(game.outcome)
    game.print_board()
    print()