from simba._compat import DeprecatedMethodAliases
import math
import ast
import operator as op


class MathParser(DeprecatedMethodAliases):
    """Safe expression evaluator over named variables and :mod:`math` functions.

    Parameters
    ----------
    vars : mapping
        Variable name to numerical value.
    math : bool, optional
        If True (default), :mod:`math` functions are available by name.

    Examples
    --------
    ::

       data = {'r': 3.4, 'theta': 3.141592653589793}
       parser = MathParser(data)
       assert parser.parse('r*cos(theta)') == -3.4
       data['theta'] =0.0
       assert parser.parse('r*cos(theta)') == 3.4
    """


    _DEPRECATED_METHOD_ALIASES = {
        "_Name": "_name",
    }

    _operators2method = {
        ast.Add: op.add,
        ast.Sub: op.sub,
        ast.BitXor: op.xor,
        ast.Or: op.or_,
        ast.And: op.and_,
        ast.Mod: op.mod,
        ast.Mult: op.mul,
        ast.Div: op.truediv,
        ast.Pow: op.pow,
        ast.FloorDiv: op.floordiv,
        ast.USub: op.neg,
        ast.UAdd: lambda a: a,
    }

    def __init__(self, vars, math=True):
        self._vars = vars
        if not math:
            self._alt_name = self._no_alt_name

    def _name(self, name):
        try:
            return self._vars[name]
        except KeyError:
            return self._alt_name(name)

    @staticmethod
    def _alt_name(name):
        if name.startswith("_"):
            raise NameError(f"{name!r}")
        try:
            return getattr(math, name)
        except AttributeError:
            raise NameError(f"{name!r}")

    @staticmethod
    def _no_alt_name(name):
        raise NameError(f"{name!r}")

    def eval_(self, node):
        if isinstance(node, ast.Expression):
            return self.eval_(node.body)
        if isinstance(node, ast.Constant) and isinstance(
            node.value, (int, float, complex)
        ):  # <number>
            return node.value
        if isinstance(node, ast.Name):
            return self._name(node.id)
        if isinstance(node, ast.BinOp):
            method = self._operators2method[type(node.op)]
            return method(self.eval_(node.left), self.eval_(node.right))
        if isinstance(node, ast.UnaryOp):
            method = self._operators2method[type(node.op)]
            return method(self.eval_(node.operand))
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise NameError(f"{node.attr!r}")
            return getattr(self.eval_(node.value), node.attr)

        if isinstance(node, ast.Call):
            return self.eval_(node.func)(
                *(self.eval_(a) for a in node.args),
                **{k.arg: self.eval_(k.value) for k in node.keywords},
            )
        else:
            raise TypeError(node)

    def parse(self, expr):
        return self.eval_(ast.parse(expr, mode="eval"))
