# Check if Bayesian Agents update their beliefs as expected
# Used in tests to check against phase 1 when voters are still independent
# Also provided to user in GUI to show how agent updates itself
from phase2.bayesian import BayesianAgent


def trace_signals(signals, reliability=0.7, prior=0.5):
    agent = BayesianAgent(agent_id=0, prior=prior)
    rows = [{'round': 0, 'signal': None, 'log_odds': agent.log_odds,
             'belief': agent.belief, 'observations': agent.observations}]
    for step, signal in enumerate(signals, 1):
        agent.observe(signal, reliability)
        rows.append({'round': step, 'signal': signal, 'log_odds': agent.log_odds,
                     'belief': agent.belief, 'observations': agent.observations})
    return rows


def main():
    print('Bayesian agent inspector: enter signals 0 or 1; press Enter to stop.')
    agent = BayesianAgent(0)
    while True:
        print(f'Observations={agent.observations} | log-odds={agent.log_odds:+.5f} | P(A)={agent.belief:.5%}')
        entry = input('Signal [0/1, input nothing to quit]: ').strip()
        if not entry:
            break
        if entry not in ('0', '1'):
            print('Please enter 0 or 1.')
            continue
        try:
            reliability = float(input('Signal reliability (e.g. 0.7): '))  # exclude 0 and 1 as it breaks log formula
            agent.observe(int(entry), reliability)
        except ValueError as exc:
            print(f'Invalid input: {exc}')
    print('Finished.')


if __name__ == '__main__':
    main()
