# gui.py
import tkinter as tk
from tkinter import messagebox

from Neuron import (
    TicTacToeNet,
    load_net,
    net_move,
    winner,
    other,
    LINES,
)


class TicTacToeGUI:
    def __init__(self, root, net=None):
        self.root = root
        self.root.title("Крестики-нолики")
        self.root.resizable(False, False)

        self.net = net
        self.board = [0] * 9
        self.player = 1
        self.game_over = False
        self.mode = None
        self.human_side = 1

        self._build_menu()
        self._build_board()

    def _build_menu(self):
        menu_frame = tk.Frame(self.root, pady=6)
        menu_frame.pack()

        tk.Button(menu_frame, text="Играть: 2 игрока",
                  command=lambda: self.start_game("pvp")).pack(side=tk.LEFT, padx=5)
        tk.Button(menu_frame, text="Играть: против нейросети",
                  command=lambda: self.start_game("pve")).pack(side=tk.LEFT, padx=5)
        tk.Button(menu_frame, text="Новая игра",
                  command=self.reset).pack(side=tk.LEFT, padx=5)

        self.status = tk.Label(self.root, text="Выберите режим игры",
                               font=("Arial", 13), pady=6)
        self.status.pack()

    def _build_board(self):
        board_frame = tk.Frame(self.root)
        board_frame.pack(padx=10, pady=10)

        self.buttons = []
        for i in range(9):
            btn = tk.Button(board_frame, text="", font=("Arial", 28, "bold"),
                            width=3, height=1,
                            command=lambda i=i: self.on_click(i))
            btn.grid(row=i // 3, column=i % 3, padx=3, pady=3)
            self.buttons.append(btn)

    def start_game(self, mode):
        if mode == "pve" and self.net is None:
            messagebox.showerror(
                "Ошибка",
                "Нейросеть не загружена.\n"
                "Сначала запустите neural.py, чтобы обучить и сохранить веса."
            )
            return
        self.mode = mode
        self.reset()

    def reset(self):
        self.board = [0] * 9
        self.player = 1
        self.game_over = False
        for btn in self.buttons:
            btn.config(text="", state=tk.NORMAL, bg="SystemButtonFace")

        if self.mode is None:
            self.status.config(text="Выберите режим игры")
        else:
            self._update_status()

    def _update_status(self):
        if self.game_over:
            return
        mark = "X" if self.player == 1 else "O"
        if self.mode == "pvp":
            self.status.config(text=f"Ход: {mark}")
        else:
            who = "Вы" if self.player == self.human_side else "Нейросеть"
            self.status.config(text=f"Ход: {mark} ({who})")

    def on_click(self, idx):
        if self.game_over or self.board[idx] != 0:
            return
        if self.mode == "pve" and self.player != self.human_side:
            return

        self.make_move(idx)

        if (self.mode == "pve" and not self.game_over
                and self.player != self.human_side):
            self.root.after(300, self.net_turn)

    def make_move(self, idx):
        self.board[idx] = self.player
        mark = "X" if self.player == 1 else "O"
        color = "#1a73e8" if self.player == 1 else "#d93025"
        self.buttons[idx].config(text=mark, state=tk.DISABLED,
                                 disabledforeground=color)

        w = winner(self.board)
        if w != 0:
            self.game_over = True
            if self.mode == "pvp":
                self.status.config(text=f"Победа {'X' if w == 1 else 'O'}!")
            else:
                self.status.config(
                    text="Вы победили!" if w == self.human_side
                    else "Нейросеть победила!")
            self._highlight_win()
            return

        if 0 not in self.board:
            self.game_over = True
            self.status.config(text="Ничья!")
            return

        self.player = other(self.player)
        self._update_status()

    def net_turn(self):
        if self.game_over:
            return
        move = net_move(self.net, self.board, self.player)
        self.make_move(move)

    def _highlight_win(self):
        w = winner(self.board)
        for a, b, c in LINES:
            if self.board[a] == self.board[b] == self.board[c] == w and w != 0:
                for i in (a, b, c):
                    self.buttons[i].config(bg="#c6efce")
                break


if __name__ == "__main__":
    net = load_net()
    root = tk.Tk()
    app = TicTacToeGUI(root, net=net)
    root.mainloop()
