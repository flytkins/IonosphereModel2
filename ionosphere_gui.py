"""Точка входа GUI для моделирования ионосферы."""

import tkinter as tk

from gui_app import IonosphereApp


def main():
    root = tk.Tk()
    app = IonosphereApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
