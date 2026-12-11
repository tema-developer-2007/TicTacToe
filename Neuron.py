# neural.py
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]


def encode(board, player):
    return np.array([x * player for x in board], dtype=np.float32)


def other(player):
    return -player


def winner(board):
    for a, b, c in LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0


def get_valid_moves(board):
    return [i for i in range(9) if board[i] == 0]


def terminal(board):
    return winner(board) != 0 or 0 not in board


def minimax(board, player):
    if winner(board) != 0:
        return winner(board) * player
    if 0 not in board:
        return 0
    best = -1000
    for move in get_valid_moves(board):
        board[move] = player
        score = -minimax(board, other(player))
        board[move] = 0
        if score > best:
            best = score
    return best


def best_move(board, player):
    best_score = -1000
    best = None
    for move in get_valid_moves(board):
        board[move] = player
        score = -minimax(board, other(player))
        board[move] = 0
        if score > best_score:
            best_score = score
            best = move
    return best



class TicTacToeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(9, 128)
        self.fc2 = nn.Linear(128, 128)
        self.policy = nn.Linear(128, 9)
        self.value = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        policy = self.policy(x)
        value = torch.tanh(self.value(x))
        return policy, value



def collect_data():
    X, Yp, Yv = [], [], []

    def rec(board, player):
        if terminal(board):
            return
        val = minimax(board, player)
        bm = best_move(board, player)
        pol = np.zeros(9, dtype=np.float32)
        pol[bm] = 1.0

        X.append(encode(board, player))
        Yp.append(pol)
        Yv.append([val])

        for move in get_valid_moves(board):
            board[move] = player
            rec(board, other(player))
            board[move] = 0

    rec([0] * 9, 1)
    return np.array(X), np.array(Yp), np.array(Yv)


def train(net, epochs=30, batch_size=64, lr=1e-3):
    X, Yp, Yv = collect_data()
    X = torch.tensor(X)
    Yp = torch.tensor(Yp)
    Yv = torch.tensor(Yv)

    opt = torch.optim.Adam(net.parameters(), lr=lr)

    for epoch in range(epochs):
        idx = torch.randperm(len(X))
        total = 0.0
        n_batches = 0
        for i in range(0, len(X), batch_size):
            b = idx[i:i + batch_size]
            xb, pb, vb = X[b], Yp[b], Yv[b]

            logits, value = net(xb)
            policy_loss = F.cross_entropy(logits, pb.argmax(dim=1))
            value_loss = F.mse_loss(value, vb)
            loss = policy_loss + value_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            n_batches += 1
        print(f"epoch {epoch + 1:2d}: loss={total / n_batches:.4f}")
    return net



def net_move(net, board, player):
    """Выбирает лучший ход по policy-голове сети."""
    if net is None:
        raise ValueError("Нейросеть не загружена")
    net.eval()
    with torch.no_grad():
        x = torch.tensor(encode(board, player)).unsqueeze(0)
        logits, _ = net(x)
        probs = F.softmax(logits, dim=1).squeeze(0).numpy()
    for i in range(9):
        if board[i] != 0:
            probs[i] = -1.0
    return int(np.argmax(probs))


MODEL_PATH = "tictactoe_net.pt"


def save_net(net, path=MODEL_PATH):
    torch.save(net.state_dict(), path)
    print(f"Веса сохранены в {path}")


def load_net(path=MODEL_PATH):
    """Возвращает обученную сеть или None, если файла нет."""
    if not os.path.exists(path):
        print(f"[neural] Файл {path} не найден.")
        return None
    net = TicTacToeNet()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    print(f"[neural] Веса загружены из {path}")
    return net

if __name__ == "__main__":
    net = TicTacToeNet()
    net = train(net, epochs=30)
    save_net(net)
    print("Готово!")
