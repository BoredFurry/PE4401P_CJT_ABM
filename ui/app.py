# Desktop interface (Tkinter + Matplotlib).
from __future__ import annotations
import threading
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import networkx as nx
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from phase1.baseline import theoretical_accuracy
from phase2.bayesian import BayesianAgent
from phase4.simulation import paired_election
from phase5.experiments import run_batch

MODES = ('independent', 'naive', 'source_aware')
LABELS = {'independent': 'Independent', 'naive': 'Naive sharing', 'source_aware': 'Source-aware'}


def get_settings(n, q, rounds, network, degree, rewiring, seed):
    n, rounds, degree, seed = int(n), int(rounds), int(degree), int(seed)
    q, rewiring = float(q), float(rewiring)
    if n < 3 or n % 2 != 1: raise ValueError('Population must be an odd integer >= 3.')
    if not 0.5 < q < 1: raise ValueError('Signal reliability must be between 0.5 and 1.')
    if not 0 <= rounds <= 30: raise ValueError('Rounds must be between 0 and 30.')
    if not 0 <= rewiring <= 1: raise ValueError('Rewiring must be between 0 and 1.')
    if network == 'small_world' and (degree < 2 or degree >= n or degree % 2):
        raise ValueError('Small-world degree must be even and between 2 and N-1.')
    return dict(n=n, q=q, rounds=rounds, network=network, degree=degree, rewiring=rewiring, seed=seed)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Condorcet Jury Theorem | ABM Research Explorer')
        self.geometry('1190x780')
        self.minsize(950, 650)
        self.configure(bg='#f4f6fa')
        style = ttk.Style(self)

        if 'clam' in style.theme_names():
            style.theme_use('clam')
        style.configure('TNotebook.Tab', padding=(18, 9))
        style.configure('TButton', padding=(9, 5))
        self.vars = {k: tk.StringVar(value=v) for k, v in {
            'n': '51', 'q': '0.60', 'rounds': '5', 'network': 'small_world',
            'degree': '4', 'rewiring': '0.10', 'seed': '42', 'mode': 'source_aware',
            'repetitions': '80'}.items()}
        ttk.Label(self, text='CONDORCET  /  AGENT-BASED MODELLING', font=('Arial', 17, 'bold')).pack(anchor='w',
                                                                                                     padx=18,
                                                                                                     pady=(14, 2))
        ttk.Label(self,
                  text='Research prototype • six integrated phases • simulation outputs, not empirical election '
                       'predictions').pack(
            anchor='w', padx=18, pady=(0, 10))
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill='both', expand=True, padx=14, pady=(0, 14))
        self.explorer = ttk.Frame(self.tabs)
        self.inspector = ttk.Frame(self.tabs)
        self.batch = ttk.Frame(self.tabs)
        self.about = ttk.Frame(self.tabs)
        for widget, name in [(self.explorer, 'Network Explorer'), (self.inspector, 'Bayesian Agent Inspector'),
                             (self.batch, 'Monte Carlo Results'), (self.about, 'Model & Phases')]:
            self.tabs.add(widget, text=name)
        self.build_explorer()
        self.build_inspector()
        self.build_batch()
        self.build_about()
        self.election = None
        self.round_idx = 0
        self.generate()

    def control(self, parent, label, key, values=None, width=12):
        frame = ttk.Frame(parent)
        frame.pack(fill='x', pady=4)
        ttk.Label(frame, text=label, width=20).pack(side='left')
        if values:
            widget = ttk.Combobox(frame, textvariable=self.vars[key], values=values, state='readonly', width=width)
        else:
            widget = ttk.Entry(frame, textvariable=self.vars[key], width=width)
        widget.pack(side='left', fill='x', expand=True)

    def settings(self):
        return get_settings(
            *(self.vars[k].get() for k in ('n', 'q', 'rounds', 'network', 'degree', 'rewiring', 'seed')))

    def build_explorer(self):
        left = ttk.Frame(self.explorer, padding=12)
        left.pack(side='left', fill='y')
        right = ttk.Frame(self.explorer, padding=10)
        right.pack(side='left', fill='both', expand=True)
        ttk.Label(left, text='Experiment parameters', font=('Arial', 12, 'bold')).pack(anchor='w', pady=(0, 8))
        for label, key, choices in [('Population (odd N)', 'n', None), ('Signal reliability', 'q', None),
                                    ('Communication rounds', 'rounds', None), ('Network type', 'network',
                                                                               ['empty', 'ring', 'small_world',
                                                                                'random', 'hub', 'complete']),
                                    ('Network degree', 'degree', None), ('Rewiring probability', 'rewiring', None),
                                    ('Random seed', 'seed', None), ('Updating rule', 'mode', list(MODES))]:
            self.control(left, label, key, choices)
        ttk.Button(left, text='Generate election', command=self.generate).pack(fill='x', pady=(15, 5))
        ttk.Button(left, text='Next communication round', command=self.next_round).pack(fill='x', pady=4)
        ttk.Button(left, text='Show final round', command=self.final_round).pack(fill='x', pady=4)
        ttk.Button(left, text='Reset to round 0', command=self.reset_round).pack(fill='x', pady=4)
        ttk.Separator(left).pack(fill='x', pady=13)
        self.stats = ttk.Label(left, text='', justify='left', font=('Consolas', 10))
        self.stats.pack(anchor='w')
        ttk.Label(left,
                  text='Green: belief favors truth=1\nOrange: belief favors truth=0\nCircle size: confidence\nEdges: '
                       'allowed communication',
                  justify='left').pack(anchor='w', pady=18)
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax_net = self.fig.add_subplot(121)
        self.ax_belief = self.fig.add_subplot(122)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.status = ttk.Label(right, text='')
        self.status.pack(anchor='w')

    def generate(self):
        try:
            cfg = self.settings()
            self.election = paired_election(**cfg)
            self.round_idx = 0
            self.draw_election()
        except Exception as e:
            messagebox.showerror('Invalid configuration', str(e))

    def next_round(self):
        if self.election:
            self.round_idx = min(self.round_idx + 1,
                                 len(self.election['conditions'][self.vars['mode'].get()]['history']) - 1)
            self.draw_election()

    def final_round(self):
        if self.election:
            self.round_idx = len(self.election['conditions'][self.vars['mode'].get()]['history']) - 1
            self.draw_election()

    def reset_round(self):
        self.round_idx = 0
        self.draw_election()

    def draw_election(self):
        if not self.election: return
        mode = self.vars['mode'].get()
        hist = self.election['conditions'][mode]['history']
        self.round_idx = min(self.round_idx, len(hist) - 1)
        row = hist[self.round_idx]
        graph = self.election['graph']
        beliefs = row['beliefs']
        truth = self.election['truth']
        self.ax_net.clear()
        self.ax_belief.clear()
        pos = nx.spring_layout(graph, seed=7)
        colors = ['#20a183' if b >= 0.5 else '#e8a15e' for b in beliefs]
        nx.draw_networkx_edges(graph, pos, ax=self.ax_net, width=0.6, alpha=0.25)
        nx.draw_networkx_nodes(graph, pos, ax=self.ax_net, node_color=colors,
                               node_size=[60 + 190 * abs(float(b) - 0.5) * 2 for b in beliefs], edgecolors='#28354c',
                               linewidths=0.4)
        self.ax_net.set_title(f'{LABELS[mode]} — round {self.round_idx}')
        self.ax_net.set_axis_off()
        self.ax_belief.hist(beliefs, bins=np.linspace(0, 1, 12), color='#4d78a8', edgecolor='white')
        self.ax_belief.set_xlim(0, 1)
        self.ax_belief.set_xlabel('P(truth = 1)')
        self.ax_belief.set_ylabel('Number of agents')
        self.ax_belief.set_title('Distribution of agent beliefs')
        self.fig.tight_layout()
        self.canvas.draw_idle()
        correct = row['collective_correct']
        n = len(beliefs)
        self.stats.configure(
            text=f'True state:       {truth}\nRound:            {self.round_idx}\n'
                 f'Majority correct: {"Yes" if correct else "No"}\nIndividual acc.:  {row["individual_accuracy"]:.1%}\n'
                 f'Mean confidence:  {row["mean_confidence"]:.1%}\nMean P(A):        {row["mean_belief_A"]:.1%}\n'
                 f'Voters:           {n}')
        self.status.configure(
            text='One election: accuracy here is a 0/1 outcome. Use Monte Carlo Results for estimated probabilities.')

    def build_inspector(self):
        outer = ttk.Frame(self.inspector, padding=18)
        outer.pack(fill='both', expand=True)
        controls = ttk.Frame(outer)
        controls.pack(side='left', fill='y', padx=(0, 25))
        ttk.Label(controls, text='Manual Bayesian update', font=('Arial', 12, 'bold')).pack(anchor='w', pady=(0, 10))
        self.prior = tk.StringVar(value='0.5')
        self.agent_q = tk.StringVar(value='0.7')
        for label, var in [('Prior P(A)', self.prior), ('Signal reliability', self.agent_q)]:
            ttk.Label(controls, text=label).pack(anchor='w', pady=(8, 0))
            ttk.Entry(controls, textvariable=var, width=18).pack(anchor='w')
        ttk.Button(controls, text='Reset agent', command=self.reset_agent).pack(fill='x', pady=(15, 4))
        ttk.Button(controls, text='Receive signal 1 (A)', command=lambda: self.add_signal(1)).pack(fill='x', pady=4)
        ttk.Button(controls, text='Receive signal 0 (B)', command=lambda: self.add_signal(0)).pack(fill='x', pady=4)
        self.agent_info = ttk.Label(controls, text='', justify='left', font=('Consolas', 11))
        self.agent_info.pack(anchor='w', pady=20)
        right = ttk.Frame(outer)
        right.pack(fill='both', expand=True)
        self.agent_fig = Figure(figsize=(7, 4), dpi=100)
        self.agent_ax = self.agent_fig.add_subplot(111)
        self.agent_canvas = FigureCanvasTkAgg(self.agent_fig, master=right)
        self.agent_canvas.get_tk_widget().pack(fill='both', expand=True)
        ttk.Label(right,
                  text='Signals are treated as new, conditionally independent evidence. Phase 4 adds source tracking.').pack(
            anchor='w')
        self.agent = None
        self.agent_history = []
        self.reset_agent()

    def reset_agent(self):
        try:
            prior = float(self.prior.get())
            self.agent = BayesianAgent(0, prior)
            self.agent_history = [self.agent.belief]
            self.draw_agent()
        except Exception as e:
            messagebox.showerror('Invalid prior', str(e))

    def add_signal(self, signal):
        try:
            self.agent.observe(signal, float(self.agent_q.get()))
            self.agent_history.append(self.agent.belief)
            self.draw_agent()
        except Exception as e:
            messagebox.showerror('Invalid signal', str(e))

    def draw_agent(self):
        self.agent_ax.clear()
        self.agent_ax.plot(range(len(self.agent_history)), self.agent_history, marker='o', color='#3676aa')
        self.agent_ax.axhline(.5, linestyle='--', color='#999999')
        self.agent_ax.set_ylim(0, 1)
        self.agent_ax.set_xlabel('Number of signals received')
        self.agent_ax.set_ylabel('Posterior P(A)')
        self.agent_ax.set_title('Belief update after each observation')
        self.agent_fig.tight_layout()
        self.agent_canvas.draw_idle()
        self.agent_info.configure(
            text=f'Observations: {self.agent.observations}\n'
                 f'Log-odds:    {self.agent.log_odds:+.4f}\nPosterior:   {self.agent.belief:.2%}')

    def build_batch(self):
        outer = ttk.Frame(self.batch, padding=15)
        outer.pack(fill='both', expand=True)
        top = ttk.Frame(outer)
        top.pack(fill='x')
        ttk.Label(top, text='Monte Carlo trials').pack(side='left', padx=(0, 8))
        ttk.Entry(top, textvariable=self.vars['repetitions'], width=9).pack(side='left')
        self.batch_btn = ttk.Button(top, text='Run paired experiment', command=self.start_batch)
        self.batch_btn.pack(side='left', padx=12)
        self.batch_status = ttk.Label(top, text='Uses current Network Explorer settings')
        self.batch_status.pack(side='left')
        self.batch_fig = Figure(figsize=(9, 5), dpi=100)
        self.batch_ax = self.batch_fig.add_subplot(111)
        self.batch_canvas = FigureCanvasTkAgg(self.batch_fig, master=outer)
        self.batch_canvas.get_tk_widget().pack(fill='both', expand=True, pady=8)
        self.batch_table = ttk.Treeview(outer, columns=('mode', 'accuracy', 'individual', 'correlation', 'confidence'),
                                        show='headings', height=4)
        for k, title in [('mode', 'Condition'), ('accuracy', 'Majority accuracy'),
                         ('individual', 'Individual accuracy'), ('correlation', 'Error correlation'),
                         ('confidence', 'Mean confidence')]:
            self.batch_table.heading(k, text=title)
            self.batch_table.column(k, width=140, anchor='center')
        self.batch_table.pack(fill='x')
        ttk.Label(outer,
                  text='Estimated majority accuracy is a Monte Carlo proportion; the dashed benchmark assumes '
                       'independent voters.').pack(
            anchor='w', pady=5)

    def start_batch(self):
        try:
            cfg = self.settings()
            reps = int(self.vars['repetitions'].get())
            if not 2 <= reps <= 2000:
                raise ValueError('Replications must be between 2 and 2000.')
        except Exception as e:
            messagebox.showerror('Invalid settings', str(e))
            return
        self.batch_btn.configure(state='disabled')
        self.batch_status.configure(text='Running experiments…')

        def worker():
            try:
                rows = run_batch(**cfg, repetitions=reps)
                self.after(0, lambda: self.show_batch(rows, cfg))
            except Exception as exc:
                msg = str(exc)
                self.after(0, lambda: self.batch_error(msg))

        threading.Thread(target=worker, daemon=True).start()

    def batch_error(self, msg):
        self.batch_btn.configure(state='normal')
        self.batch_status.configure(text='Experiment failed')
        messagebox.showerror('Experiment error', msg)

    def show_batch(self, rows, cfg):
        self.batch_btn.configure(state='normal')
        self.batch_status.configure(text='Completed')
        self.batch_ax.clear()
        for mode in MODES:
            r = [x for x in rows if x['mode'] == mode]
            self.batch_ax.plot([x['round'] for x in r], [x['collective_accuracy'] for x in r], marker='o',
                               label=LABELS[mode])
        self.batch_ax.axhline(theoretical_accuracy(cfg['n'], cfg['q']), linestyle='--', color='#555',
                              label='Exact CJT baseline')
        self.batch_ax.set_ylim(0, 1.03)
        self.batch_ax.set_xlabel('Communication round')
        self.batch_ax.set_ylabel('Estimated correct-majority probability')
        self.batch_ax.legend()
        self.batch_fig.tight_layout()
        self.batch_canvas.draw_idle()
        for i in self.batch_table.get_children(): self.batch_table.delete(i)
        for mode in MODES:
            r = next(x for x in rows if x['mode'] == mode and x['round'] == cfg['rounds'])
            self.batch_table.insert('', 'end', values=(
                LABELS[mode], f'{r["collective_accuracy"]:.1%}', f'{r["individual_accuracy"]:.1%}',
                f'{r["error_correlation"]:.3f}', f'{r["mean_confidence"]:.1%}'))

    def build_about(self):
        text = ('PHASE 1 — Implement Classical CJT\n\n'
                'PHASE 2 — Implement Bayesian agents\n\n'
                'PHASE 3 — Create Networks based on studied topologies: ring, small-world, random, hub, complete, '
                'empty.\n\n'
                'PHASE 4 — Implement Synchronous evidence exchange mechanisms: independent, naive, source-aware.\n\n'
                'PHASE 5 — Monte Carlo to collect data on: collective/individual accuracy, error correlation, '
                'confidence.\n\n'
                'PHASE 6 — Check Robustness: population, reliability and topology sensitivity sweeps.\n\n'
                'Assumptions: stylised symmetric signals, truthful message transmission, fixed graphs,\n'
                'source-aware agents perfectly recognise evidence IDs, naive agents count every message.\n'
                'Note: These are simulation assumptions, not empirical claims about voters.')
        ttk.Label(self.about, text=text, justify='left', font=('Arial', 12), padding=25).pack(anchor='nw')


def main():
    App().mainloop()


if __name__ == '__main__': main()
