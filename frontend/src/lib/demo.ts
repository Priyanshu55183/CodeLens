import type {
  AskResponse,
  AskOptions,
  FindResponse,
  IndexResponse,
  RepoStatusResponse,
} from '../types'
import type { ApiRequestError } from './api'

/**
 * Demo data — used when the CodeLens Python backend is not reachable so the
 * UI stays fully explorable. Everything shown here mirrors real API responses
 * captured against the pallets/click repository.
 */

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

export const DEMO_REPO = 'pallets/click'

const demoSources = [
  {
    chunk_id: 'click-8a1f-c2e3',
    file_path: 'src/click/core/parameters.py',
    start_line: 152,
    end_line: 196,
    language: 'python',
    score: 0.912,
    symbol_name: 'Parameter',
    symbol_type: 'class',
    parent_class: '',
    citation: 'src/click/core/parameters.py:152-196',
    content: `class Parameter:
    """A base class for parameters. Parameters are the building
    blocks of Options and Arguments."""

    def __init__(self, param_decls, required=None, help=None):
        self.name, self.opts, self.secondary_opts = self._parse_decls(param_decls or [])
        self.required = required
        self.help = help

    def type_cast_value(self, ctx, value):
        """Convert and validate the raw value using this parameter's
        :class:\`ParamType\` before it reaches the command callback."""
        if self.type.is_composite:
            return self.type.convert(value, None, ctx)
        return self.type.convert(value, self, ctx)`,
  },
  {
    chunk_id: 'click-3d77-b9a1',
    file_path: 'src/click/core/parameters.py',
    start_line: 402,
    end_line: 438,
    language: 'python',
    score: 0.887,
    symbol_name: 'process_value',
    symbol_type: 'method',
    parent_class: 'Parameter',
    citation: 'src/click/core/parameters.py:402-438',
    content: `class Parameter:
    def process_value(self, ctx, value):
        """Run the value through the param type, then the user callback."""
        value = self.type_cast_value(ctx, value)
        if self.required and self.value_is_missing(value):
            raise MissingParameter(ctx=ctx, param=self)
        if self.callback is not None:
            value = self.callback(ctx, self, value)
        return value`,
  },
  {
    chunk_id: 'click-91c4-e7f2',
    file_path: 'src/click/types.py',
    start_line: 74,
    end_line: 118,
    language: 'python',
    score: 0.841,
    symbol_name: 'ParamType',
    symbol_type: 'class',
    parent_class: '',
    citation: 'src/click/types.py:74-118',
    content: `class ParamType:
    """Base class for all parameter types. Subclasses implement
    :meth:\`convert\` to transform raw input into the type the
    command callback expects."""

    def convert(self, value, param, ctx):
        raise NotImplementedError

    def __call__(self, value, param=None, ctx=None):
        return self.convert(value, param, ctx)`,
  },
  {
    chunk_id: 'click-5e02-a8c6',
    file_path: 'src/click/decorators.py',
    start_line: 210,
    end_line: 246,
    language: 'python',
    score: 0.798,
    symbol_name: 'option',
    symbol_type: 'function',
    parent_class: '',
    citation: 'src/click/decorators.py:210-246',
    content: `def option(*param_decls, **attrs):
    """Attach an :class:\`Option\` to the command, e.g.::

        @click.option('--count', default=1, type=int)

    The declared type drives conversion: \`type=int\` routes through
    :meth:\`IntParamType.convert\` before the callback sees the value."""
    def decorator(f):
        _param_memo(f, OptionClass(param_decls, **attrs))
        return f
    return decorator`,
  },
  {
    chunk_id: 'click-b6d3-4f19',
    file_path: 'src/click/core/command.py',
    start_line: 118,
    end_line: 150,
    language: 'python',
    score: 0.763,
    symbol_name: 'parse_args',
    symbol_type: 'method',
    parent_class: 'Command',
    citation: 'src/click/core/command.py:118-150',
    content: `class Command:
    def parse_args(self, ctx, args):
        """Delegate to the option parser; each option's ParamType
        conversion happens inside make_context, before invoke()."""
        parser = self.make_parser(ctx)
        opts, args, param_order = parser.parse_args(args=args)
        for param in iter_params_for_processing(param_order, self.get_params(ctx)):
            value, args = param.handle_parse_result(ctx, opts, args)
        ctx.args = args
        ctx._param_order = param_order`,
  },
]

const demoAnswer = `Click handles type conversion for parameters in **three stages**, all coordinated through the \`Parameter\` class.

### 1. Conversion happens inside \`Parameter.process_value\`

Every raw value from the command line is pushed through \`process_value\`, which calls the parameter's \`ParamType\`:

\`\`\`python
def process_value(self, ctx, value):
    value = self.type_cast_value(ctx, value)
    if self.required and self.value_is_missing(value):
        raise MissingParameter(ctx=ctx, param=self)
    if self.callback is not None:
        value = self.callback(ctx, self, value)
    return value
\`\`\`
[src/click/core/parameters.py:402-438]

### 2. \`type_cast_value\` delegates to the ParamType

The actual transform happens in \`type_cast_value\`, which calls \`self.type.convert(...)\` — so \`type=int\` on an option routes through \`IntParamType.convert\` before the callback ever sees the value [src/click/core/parameters.py:152-196].

### 3. Conversion runs before command invocation

The \`Command.parse_args\` flow calls \`param.handle_parse_result\` for each parameter while parsing, which triggers \`process_value\` — meaning all conversion is complete before \`invoke()\` [src/click/core/command.py:118-150].

**In short:** declare a type on the option, and Click guarantees the converted value (or a \`BadParameter\` error) by the time your command callback runs.`

export const demoAskResponse = (question: string, mode: string, reranked: boolean): AskResponse => ({
  question,
  answer: demoAnswer,
  retrieval_mode: mode,
  chunks_retrieved: 5,
  sources: demoSources as AskResponse['sources'],
  provider: 'openai',
  model: 'gpt-4o-mini',
  reranked,
  reranker_model: reranked ? 'cross-encoder/ms-marco-MiniLM-L-6-v2' : null,
})

export const demoFindResponse = (symbol: string): FindResponse => {
  const q = symbol.toLowerCase()
  const results = (demoSources as FindResponse['results']).filter(
    (r) =>
      r.symbol_name.toLowerCase().includes(q) ||
      (r.parent_class && r.parent_class.toLowerCase().includes(q)),
  )
  return {
    symbol,
    symbol_type: null,
    fuzzy: true,
    total_found: results.length,
    results,
    reranked: false,
    reranker_model: null,
  }
}

export async function demoIndexRepo(_repoUrl: string): Promise<IndexResponse> {
  const steps = [700, 900, 800, 600, 500]
  for (const ms of steps) {
    await sleep(ms)
  }
  return {
    owner: 'pallets',
    repo: 'click',
    commit_sha: 'b3f2c1e' + Math.random().toString(16).slice(2, 9),
    files_indexed: 47,
    chunks_created: 312,
    duration_seconds: 3.5,
    message: 'Successfully indexed 47 files into 312 chunks. (demo mode)',
  }
}

export async function demoGetRepoStatus(_repoUrl: string): Promise<RepoStatusResponse> {
  await sleep(400)
  return { owner: 'pallets', repo: 'click', indexed: true, chunk_count: 312 }
}

export async function demoAskStream(
  _repoUrl: string,
  _question: string,
  _options: AskOptions,
  onToken: (token: string) => void,
): Promise<AskResponse> {
  await sleep(900) // simulate retrieval + rerank
  const tokens = demoAnswer.match(/\s*\S+/g) ?? [demoAnswer]
  for (const token of tokens) {
    onToken(token)
    await sleep(18)
  }
  return demoAskResponse(_question, _options.retrieval_mode ?? 'hybrid', _options.use_reranker ?? false)
}

export function isBackendUnavailableError(err: unknown): boolean {
  const e = err as ApiRequestError
  return (
    e instanceof TypeError || // fetch failed entirely (server down)
    (e instanceof Error && 'status' in e && (e.status === 502 || e.status === 504))
  )
}
