"""Compare the reachable selection and call for a registered sklearn kernel."""
import __future__
import dis
import inspect
from inspect import CO_NESTED, CO_VARARGS, CO_VARKEYWORDS
import sys
from types import CodeType


_RENAMABLE = ('PAIRWISE_KERNEL_FUNCTIONS', '_parallel_pairwise')
# These flags describe source metadata rather than the operation or its call.
_METADATA_FLAGS = CO_NESTED | __future__.annotations.compiler_flag | getattr(inspect, 'CO_HAS_DOCSTRING', 0)
_LOCAL_MOVES = {
    'LOAD_FAST': ('load',), 'LOAD_FAST_CHECK': ('load',), 'LOAD_FAST_BORROW': ('load',),
    'STORE_FAST': ('store',), 'STORE_FAST_STORE_FAST': ('store', 'store'),
    'STORE_FAST_LOAD_FAST': ('store', 'load'), 'LOAD_FAST_LOAD_FAST': ('load', 'load'),
    'LOAD_FAST_BORROW_LOAD_FAST_BORROW': ('load', 'load'),
    'LOAD_DEREF': ('load',), 'STORE_DEREF': ('store',), 'LOAD_CLOSURE': ('cell',),
}
# The caller supplies an ordinary registered name and the default filter=False.
# Both the conditions and their order must match the compiled reference.
_CONDITIONS = (('truth', False), ('truth', False), ('truth', True), ('truth', False))
_SERIAL_CONDITIONS = tuple((('none', y_is_none), ('truth', True)) for y_is_none in (False, True))
# In the threaded branch the final guard first tests X is Y or Y is None.
# Cover all three short-circuit paths. Its func-is-euclidean test is false
# for the live distinct named evaluator checked by the caller.
_PARALLEL_CONDITIONS = tuple(
    (('none', y_is_none), ('truth', False)) + guard
    for y_is_none in (False, True)
    for guard in ((('truth', True), ('truth', False)),
                  (('truth', False), ('none', True), ('truth', False)),
                  (('truth', False), ('none', False))))


def encode_cleanup_table(entries):
    """Encode known reference entries and compare with the running compiler."""
    table = bytearray()
    for start, end, target, depth, lasti in entries:
        # CPython uses code units and big-endian groups of six bits. Callers
        # first reproduce the compiler's entire table before trying a variant.
        fields = (start // 2, (end - start) // 2, target // 2, depth * 2 + lasti)
        for index, value in enumerate(fields):
            groups = [value & 63]
            while value > 63:
                value >>= 6
                groups.append(64 | (value & 63))
            if index == 0:
                groups[-1] |= 128
            table.extend(reversed(groups))
    return bytes(table)


def _active_paths(code, decisions, nested=None):
    # dis formats even dormant constants for display. Resolve active literals
    # from the original table below, without invoking caller-defined reprs.
    descriptor = code.replace(co_consts=(None,) * len(code.co_consts))
    instructions = list(dis.get_instructions(descriptor))
    offsets = {op.offset: i for i, op in enumerate(instructions)}
    handlers = dis.Bytecode(code).exception_entries
    return [_follow_path(code, steps, instructions, offsets, handlers, nested) for steps in decisions]


def _argument_slots(code):
    return (code.co_argcount + code.co_kwonlyargcount
            + bool(code.co_flags & CO_VARARGS) + bool(code.co_flags & CO_VARKEYWORDS))


def _follow_path(code, conditions, instructions, offsets, handlers, nested):
    # Compare local slots by role, including when dormant code introduced new
    # local names. A checked and an unchecked load agree only for a bound slot.
    nargs = _argument_slots(code)
    bound = dict(zip(code.co_varnames[:nargs], range(nargs)))
    cells = set()
    path = []
    branch = i = 0
    while i < len(instructions):
        op = instructions[i]
        name, arg = op.opname, op.arg
        i += 1
        end = instructions[i].offset if i < len(instructions) else len(code.co_code)
        if any(h.start < end and op.offset < h.end for h in handlers):
            return None
        if name == 'EXTENDED_ARG':
            continue  # dis has included the high bits in the next argument
        if name == 'JUMP_FORWARD' or name.startswith('POP_JUMP'):
            if name != 'JUMP_FORWARD':
                if branch == len(conditions):
                    return None
                kind, outcome = conditions[branch]
                if kind == 'truth' and name.endswith(('IF_TRUE', 'IF_FALSE')):
                    take = outcome == name.endswith('IF_TRUE')
                elif kind == 'none' and name.endswith(('IF_NONE', 'IF_NOT_NONE')):
                    take = outcome == name.endswith('IF_NONE')
                else:
                    return None
                path.append(('test', kind))
                branch += 1
                if not take:
                    continue
            target = offsets.get(op.argval, -1)
            # A branch into the middle of a prefixed operand would execute a
            # different argument from the whole operand decoded by dis.
            if target < i or instructions[target - 1].opname == 'EXTENDED_ARG':
                return None
            i = target
        elif name in ('NOT_TAKEN', 'NOP'):
            continue
        elif name == 'MAKE_CELL':
            # A threaded generator can capture otherwise ordinary locals.
            # Its capture of the cell and a read of its value stay distinct.
            if path or op.argval not in code.co_cellvars or op.argval in cells:
                return None
            cells.add(op.argval)
        elif name in _LOCAL_MOVES:
            # Recent compilers fuse two local operations and borrow references
            # on this path. Expanding them retains operand order and direction.
            names = op.argval if type(op.argval) is tuple else (op.argval,)
            moves = _LOCAL_MOVES[name]
            if len(names) != len(moves):
                return None
            for local, action in zip(names, moves):
                if local in cells and action == 'load' and name != 'LOAD_DEREF':
                    action = 'cell'  # newer compilers use a fast load for a closure
                if name in ('LOAD_DEREF', 'STORE_DEREF', 'LOAD_CLOSURE') and local not in cells:
                    return None
                if action == 'store' and local in cells and name != 'STORE_DEREF':
                    return None
                if action == 'store':
                    bound.setdefault(local, len(bound))
                elif local not in bound:
                    return None
                path.append((action, bound[local]))
        elif op.opcode in dis.hasfree:
            return None
        elif op.opcode in dis.hasname:
            # Name-table indices can shift when dormant branches change. Keep
            # the call's NULL bit and Python 3.15's eager/lazy import mode.
            if name == 'LOAD_GLOBAL':
                flags = arg & 1
            elif name == 'LOAD_ATTR':
                flags = arg & 1 if sys.version_info >= (3, 12) else 0
            elif name == 'IMPORT_NAME':
                flags = arg & 3 if sys.version_info >= (3, 15) else 0
            elif name in ('IMPORT_FROM', 'LOAD_METHOD'):
                flags = 0
            else:
                return None
            path.append((name, flags, op.argval))
        elif op.opcode in dis.hasconst:
            value = code.co_consts[arg]
            if type(value) is CodeType and nested is not None:
                # The compiler packs closure cells in lexical name order.
                # Keep their actual positions for the generator's free loads,
                # and compare the outer tuple by the roles it contains.
                count = len(value.co_freevars)
                captures = path[-count-1:-1]
                if (not count or len(captures) != count or path[-1] != ('BUILD_TUPLE', count)
                        or any(move[0] != 'cell' for move in captures)):
                    return None
                roles = tuple(move[1] for move in captures)
                path[-count-1:-1] = [('captures', tuple(sorted(roles)))]
                path.append((name, CodeType))
                nested.append((value, roles))
                continue
            # Newer compilers store the writer's literal ':' as a slice.
            if not (value is None or value is Ellipsis or type(value) in (int, str)
                    or (type(value) is tuple and all(type(s) is str for s in value))
                    or (type(value) is slice and value.start is value.stop is value.step is None)):
                return None
            path.append((name, type(value), value))
            if name == 'RETURN_CONST':
                return path if branch == len(conditions) else None
        else:
            if name == 'RESUME' and cells != set(code.co_cellvars):
                return None
            path.append((name, arg))
            if name == 'RETURN_VALUE':
                return path if branch == len(conditions) else None
    return None


def _same_arguments(code, ref, positional=0):
    # Only discard names for parameters supplied by position by the verified
    # caller. The executor checks **kwds against those slots for each call.
    named = ref.co_argcount + ref.co_kwonlyargcount
    return (code.co_argcount == ref.co_argcount and code.co_kwonlyargcount == ref.co_kwonlyargcount
            and (code.co_posonlyargcount == ref.co_posonlyargcount
                 or max(code.co_posonlyargcount, ref.co_posonlyargcount) <= positional)
            and code.co_varnames[positional:named] == ref.co_varnames[positional:named]
            and not (code.co_flags ^ ref.co_flags) & ~_METADATA_FLAGS)


def _match_bindings(actual, expected, renamable, bindings):
    if expected is None or len(expected) != len(actual):
        return False
    for observed, wanted in zip(actual, expected):
        if wanted[0] == 'LOAD_GLOBAL' and wanted[2] in renamable:
            if (observed[:2] != wanted[:2]
                    or bindings.setdefault(wanted[2], observed[2]) != observed[2]):
                return False
        elif observed != wanted:
            return False
    return True


def named_dispatch_layout(code, references):
    """Return live binding names when the named path matches a known selector."""
    if code.co_freevars or len(set(code.co_varnames)) != len(code.co_varnames):
        return None
    try:
        actual, = _active_paths(code, (_CONDITIONS,))
        if actual is None:
            return None
        for variants in references.values():
            for ref in variants:
                if not _same_arguments(code, ref):
                    continue
                expected, = _active_paths(ref, (_CONDITIONS,))
                bindings = {}
                if _match_bindings(actual, expected, _RENAMABLE, bindings):
                    return tuple(bindings[name] for name in _RENAMABLE)
    except (AssertionError, IndexError, KeyError, ValueError):
        # An unfamiliar code descriptor cannot establish this dispatch.
        pass
    return None


def executor_layout(code, references, roles, same_body=None):
    """Return the globals used as input helper and (for threaded calls) writer."""
    if code.co_freevars or len(set(code.co_varnames)) != len(code.co_varnames):
        return None
    try:
        decisions = _PARALLEL_CONDITIONS if same_body is not None else _SERIAL_CONDITIONS
        bodies = [] if same_body is not None else None
        paths = _active_paths(code, decisions, bodies)
        if any(path is None for path in paths):
            return None
        for ref in references:
            if not _same_arguments(code, ref, positional=4):
                continue
            expected = [] if bodies is not None else None
            wanted = _active_paths(ref, decisions, expected)
            bindings = {}
            if not all(_match_bindings(a, b, roles, bindings) for a, b in zip(paths, wanted)):
                continue
            if bodies is None or (len(bodies) == len(expected) and
                                  all(same_body(a, b) for a, b in zip(bodies, expected))):
                return tuple(bindings[name] for name in roles)
    except (AssertionError, IndexError, KeyError, ValueError):
        pass
    return None


# Include every control path through the input helpers. In particular, this
# also covers None and non-NumPy inputs without assuming that an upstream
# namespace predicate or a particular dtype comparison will return True.
_OR_TESTS = ((('truth', True),),
             (('truth', False), ('truth', True)),
             (('truth', False), ('truth', False)))
_AND_TESTS = ((('truth', False),),
              (('truth', True), ('truth', False)),
              (('truth', True), ('truth', True)))
_FLOAT_INPUT_CONDITIONS = tuple(
    x + y + dtype for x in _OR_TESTS
    for y in ((('none', True),),) + tuple((('none', False),) + test for test in _OR_TESTS)
    for dtype in _AND_TESTS)


def _local_value_flow(path, nargs):
    """Remove fast-local moves, retaining every operation and its stack input."""
    # A value originates in an argument or on the stack following a specific
    # operation. Local assignment can retain that value across other calls,
    # overwrites and branch joins. No calls, reads of attributes, or other
    # evaluations are removed, including ones whose results go unused.
    locals_ = {slot: (-1, slot) for slot in range(nargs)}
    operations = []
    popped = 0
    pushed = []
    for instruction in path:
        action = instruction[0]
        if action == 'load':
            pushed.append(locals_[instruction[1]])
        elif action == 'store':
            if pushed:
                value = pushed.pop()
            else:
                value = (len(operations), popped)
                popped += 1
            locals_[instruction[1]] = value
        else:
            # Popping values and putting the same values back in their
            # original positions leaves that part of the stack unchanged.
            restored = 0
            while (restored < len(pushed) and popped
                   and pushed[restored] == (len(operations), popped - 1)):
                restored += 1
                popped -= 1
            if popped or restored < len(pushed):
                operations.append(('stack', popped, tuple(pushed[restored:])))
            operations.append(instruction)
            popped = 0
            pushed = []
    return operations


def _value_layout(code, references, conditions, roles, positional):
    if code.co_freevars or code.co_cellvars or len(set(code.co_varnames)) != len(code.co_varnames):
        return None
    try:
        actual = _active_paths(code, conditions)
        if any(path is None for path in actual):
            return None
        actual = [_local_value_flow(path, _argument_slots(code)) for path in actual]
        for reference in references:
            if not _same_arguments(code, reference, positional):
                continue
            expected = _active_paths(reference, conditions)
            bindings = {}
            if all(path is not None and _match_bindings(
                    observed, _local_value_flow(path, _argument_slots(reference)), roles, bindings)
                   for observed, path in zip(actual, expected)):
                return bindings
    except (AssertionError, IndexError, KeyError, ValueError):
        pass
    return None


def normalizer_layout(code, references, *, array_api):
    """Both arrays are passed by position. The array-API namespace uses xp=."""
    conditions = _OR_TESTS if array_api else _FLOAT_INPUT_CONDITIONS
    roles = ('_return_float_dtype',) if array_api else ()
    return _value_layout(code, references, conditions, roles, positional=2)


def writer_matches(code, reference):
    """Match the single evaluation, block orientation, destination and slice."""
    return _value_layout(code, (reference,), ((),), (), positional=3) is not None
