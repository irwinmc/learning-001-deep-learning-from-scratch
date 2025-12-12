class Man:
    def __init__(self, name):
        self.name = name
        print(f"{self.name} was created")

    def hello(self):
        print(f"Hello, {self.name}")

    def goodbye(self):
        print(f"Goodbye, {self.name}")


m = Man("Mike")
m.hello()
m.goodbye()
