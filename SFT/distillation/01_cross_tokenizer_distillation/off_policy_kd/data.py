"""Recover exact published assistant text and independently tokenize the teacher."""
from dataclasses import dataclass
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

BYTE_DECODER = {value:key for key,value in bytes_to_unicode().items()}
TEACHER_SYSTEM = (
    'Follow the requested thinking budget. Begin with <budget>zero</budget>, '
    '<budget>low</budget>, <budget>medium</budget>, or <budget>high</budget> as requested. '
    'For zero, omit the thinking block. Otherwise put reasoning in <think>...</think>. '
    'Put the final MySQL query in <sql>...</sql>. If the supplied schema cannot '
    'answer the question, explain the missing context instead of inventing SQL. '
    'Do not add prose outside these response fields except the final abstention.'
)


@dataclass(frozen=True)
class PairedExample:
    """Single unpacked sequence pair with completion-relative UTF-8 spans.

    Starts point at the first assistant content token, not its predictor.
    Both sequences include their own EOS; each loss uses predictor index t-1.
    """
    student_ids: list
    teacher_ids: list
    student_start: int
    teacher_start: int
    student_offsets: list
    teacher_offsets: list
    student_targets: list
    teacher_targets: list
    text: str
    kind: str
    budget: str

    @property
    def target_count(self): return len(self.student_targets)


def completion_offsets(tokenizer, text, expected_ids=None):
    """ByteLevel BPE offsets without losing split Unicode bytes.

    Fast-tokenizer character offsets can overlap for split UTF-8 bytes. Instead
    invert the GPT-2 ByteLevel alphabet and verify exact reconstruction. A
    tokenizer that cannot represent the original bytes is rejected, not aligned
    approximately by dropping its tail. EOS is added separately by pair_example.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    if expected_ids is not None and ids != expected_ids:
        raise ValueError('Assistant retokenization changed the published IDs')
    pieces=[]; offsets=[]; cursor=0
    for value in ids:
        token=tokenizer.convert_ids_to_tokens(value)
        try: piece=bytes(BYTE_DECODER[c] for c in token)
        except KeyError as exc: raise ValueError('Only lossless ByteLevel content is supported') from exc
        if not piece: raise ValueError('Empty content token')
        offsets.append((cursor,cursor+len(piece)));cursor+=len(piece);pieces.append(piece)
    if b''.join(pieces)!=text.encode('utf8'):
        raise ValueError('Tokenizer bytes differ from assistant text; no silent UNK fallback')
    return ids, offsets


def pair_example(row, student_tokenizer, teacher_tokenizer, teacher_context=8192):
    """Build teacher forcing inputs without inserting reference SQL in the prompt.

    Published data has exactly one user/assistant turn. Teacher gets its native
    chat template plus a formatting instruction; student IDs/masks are unchanged.
    Prompt and completion are encoded separately to preserve loss boundaries.
    """
    if row.get('split','train') != 'train': raise ValueError('Only TRAIN rows enter D2')
    spans=row['assistant_spans']
    if len(spans)!=1: raise ValueError('D2 requires one assistant turn')
    start,stop=spans[0]['start'],spans[0]['stop']
    ids=row['input_ids']; labels=row['labels']
    if stop!=len(ids) or ids[-1]!=student_tokenizer.eos_token_id or start<1:
        raise ValueError('Invalid assistant boundary or EOS')
    if labels!=[-100]*start+ids[start:]: raise ValueError('Published assistant mask differs')
    prompt=student_tokenizer.decode(ids[:start],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    if not prompt.startswith('User:\n') or not prompt.endswith('\n\nAssistant:\n'):
        raise ValueError('Unexpected published role format')
    user=prompt[len('User:\n'):-len('\n\nAssistant:\n')]
    text=student_tokenizer.decode(ids[start:stop-1],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    _,s_offsets=completion_offsets(student_tokenizer,text,ids[start:stop-1])
    t_content,t_offsets=completion_offsets(teacher_tokenizer,text)
    teacher_prompt=teacher_tokenizer.apply_chat_template([
        dict(role='system',content=TEACHER_SYSTEM),dict(role='user',content=user)
    ],tokenize=True,add_generation_prompt=True)
    if teacher_tokenizer.eos_token_id is None: raise ValueError('Teacher EOS is required')
    teacher_ids=list(teacher_prompt)+t_content+[teacher_tokenizer.eos_token_id]
    if len(ids)>4096 or len(teacher_ids)>teacher_context:
        raise ValueError('Whole example exceeds context; refusing silent truncation')
    end=len(text.encode('utf8'))
    return PairedExample(list(ids),teacher_ids,start,len(teacher_prompt),
        s_offsets+[(end,end)],t_offsets+[(end,end)],list(ids[start:]),
        t_content+[teacher_tokenizer.eos_token_id],text,row['kind'],row['budget'])
