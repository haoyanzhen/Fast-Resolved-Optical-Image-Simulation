import torch


class Mockobject(object):
    def __init__(self, location, spec=None) -> None:
        super().__init__(Mockobject)
        self.location = location
        self.spec = spec

        
class Star(Mockobject):
    def __init__(self, location, mag, spec=None) -> None:
        super().__init__(Star)
        self.mag = mag


class SmallBody(Mockobject):
    def __init__(self, location, mag, velocity, spec=None):
        super().__init__(SmallBody, location)
        self.velocity = velocity

class Galaxy(Mockobject):
    def __init__(self, location, position, size, **args):
        super().__init__(Galaxy, position)
        self.size = size