"""Constrain greedy event ordering using only already emitted tokens.

EOS is always available, even after a shift or a partial event, to permit
silence and abstention. No minimum number of voices or notes is imposed.
"""
from . import events as ev


class GreedyGrammar:
    def __init__(self,previous,frames=500):
        if not previous or previous[-1]!=ev.TIE or not 0<frames<=ev.WINDOW*ev.FPS:
            raise ValueError('invalid carry or frame count')
        self.frames=frames
        self.notes={p:{} for p in ev.PART_TOKENS}
        part=None
        for value in previous[:-1]:
            if value in self.notes:
                part=value
            elif ev.PITCH<=value<ev.OFF and part is not None and value not in self.notes[part]:
                self.notes[part][value]=-1
            else: raise ValueError('invalid predicted ties')
        self.time=0
        self.part=None
        self.velocity=None
        self.stage='boundary'
        self._choices=None

    def allowed(self):
        if self.stage=='end': return ()
        if self._choices is not None: return self._choices
        options=[ev.EOS]
        if self.stage=='boundary':
            options.extend(range(ev.SHIFT+self.time+1,ev.SHIFT+self.frames))
        if self.stage in ('boundary','shift'):
            options.extend(p for p in ev.PART_TOKENS if p!=self.part)
        if self.part is not None:
            active=self.notes[self.part]
            releases=[key for key,onset in active.items() if onset<self.time]
            if self.stage!='velocity':
                if len(active)<128 and self.velocity!=ev.ON: options.append(ev.ON)
                if releases and self.velocity!=ev.OFF: options.append(ev.OFF)
            if self.velocity==ev.ON:
                options.extend(p for p in range(ev.PITCH,ev.OFF) if p not in active)
            elif self.velocity==ev.OFF:
                options.extend(releases)
        self._choices=tuple(options)
        return self._choices

    def accept(self,token):
        if token not in self.allowed(): raise ValueError('invalid choral transition')
        self._choices=None
        if token==ev.EOS:
            self.stage='end'
        elif token in self.notes:
            self.part=token
            self.stage='part'
        elif ev.SHIFT<=token<ev.PITCH:
            self.time=token-ev.SHIFT
            self.stage='shift'
        elif token in (ev.ON,ev.OFF):
            self.velocity=token
            self.stage='velocity'
        else:
            active=self.notes[self.part]
            if self.velocity==ev.ON: active[token]=self.time
            else: del active[token]
            self.stage='boundary'
