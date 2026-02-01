from tqdm import tqdm
import torch

class Engine(object):
    def __init__(self):
        hook_names = [
            'on_start', 'on_start_epoch', 'on_sample', 'on_forward',
            'on_backward', 'on_end_epoch', 'on_update', 'on_end'
        ]
        self.hooks = {name: (lambda state: None) for name in hook_names}

    def train(self, **kwargs):
        # 1) build initial state dict, including val_loader
        state = {
            'model':        kwargs['model'],
            'loader':       kwargs['loader'],
            'val_loader':   kwargs.get('val_loader', None),
            'optim_method': kwargs['optim_method'],
            'optim_config': kwargs['optim_config'],
            'max_epoch':    kwargs['max_epoch'],
            'epoch':        0,
            't':            0,
            'batch':        0,
            'stop':         False,
            'train_loss':   0.0,
            'train_acc':    0.0,
            'val_loss':     0.0,
            'val_acc':      0.0,
            'best_val_loss': float('inf'),
            'epochs_no_improve': 0
        }
        state['optimizer'] = state['optim_method'](
            state['model'].parameters(), **state['optim_config']
        )

        # fire on_start once
        self.hooks['on_start'](state)

        # main loop
        while state['epoch'] < state['max_epoch'] and not state['stop']:
            state['model'].train()
            self.hooks['on_start_epoch'](state)

            state['epoch_size'] = len(state['loader'])
            epoch_losses = []
            epoch_accs   = []

            for sample in tqdm(
                state['loader'],
                desc=f"Epoch {state['epoch']+1} train"
            ):
                state['sample'] = sample
                self.hooks['on_sample'](state)

                state['optimizer'].zero_grad()
                loss, output = state['model'].loss(sample)

                # accumulate into the *local* lists
                epoch_losses.append(loss.item())
                epoch_accs.append(output.get('acc', 0.0))

                # update state so hooks can see them
                state['loss']   = loss.item()
                state['output'] = output
                state['epoch_losses'] = epoch_losses
                state['epoch_accs']   = epoch_accs

                self.hooks['on_forward'](state)
                loss.backward()
                self.hooks['on_backward'](state)
                state['optimizer'].step()

                state['t']     += 1
                state['batch'] += 1
                self.hooks['on_update'](state)

            # now average the *local* lists (which are non-empty if the loader had samples)
            if epoch_losses:
                state['train_loss'] = sum(epoch_losses) / len(epoch_losses)
                state['train_acc']  = (sum(epoch_accs) / len(epoch_accs)) * 100
            else:
                state['train_loss'] = 0.0
                state['train_acc']  = 0.0

            state['epoch'] += 1
            state['batch'] = 0

            # validation (if provided)
            if state['val_loader'] is not None:
                state['model'].eval()
                val_losses = []
                val_accs   = []
                with torch.no_grad():
                    for sample in state['val_loader']:
                        loss, output = state['model'].loss(sample)
                        val_losses.append(loss.item())
                        val_accs.append(output.get('acc', 0.0))
                if val_losses:
                    state['val_loss'] = sum(val_losses) / len(val_losses)
                    state['val_acc']  = (sum(val_accs) / len(val_accs)) * 100
                else:
                    state['val_loss'] = 0.0
                    state['val_acc']  = 0.0

            # fire end-of-epoch hook (e.g. save checkpoint)
            self.hooks['on_end_epoch'](state)

        # fire final hook
        self.hooks['on_end'](state)
