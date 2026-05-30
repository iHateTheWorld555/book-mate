from ai_chat import ContextManager


def test_清除旧工具结果() -> None:
    cm = ContextManager(context_window=1000, keep_recent=2)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1", "content": "A" * 500},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t2"}]},
        {"role": "tool", "tool_call_id": "t2", "content": "B" * 500},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t3"}]},
        {"role": "tool", "tool_call_id": "t3", "content": "C" * 500},
    ]
    result = cm.microcompact(messages)
    assert result[2]["content"] == "[Old tool result cleared]"
    assert len(result[4]["content"]) > 10
    assert len(result[6]["content"]) > 10


def test_保留非工具消息() -> None:
    cm = ContextManager(context_window=1000, keep_recent=2)
    messages = [{"role": "user", "content": "重要问题"}, {"role": "assistant", "content": "重要回答"}]
    result = cm.microcompact(messages)
    assert result[0]["content"] == "重要问题"
    assert result[1]["content"] == "重要回答"


def test_粗略估算() -> None:
    cm = ContextManager(context_window=1000)
    tokens = cm.estimate_tokens("Hello world")
    assert 2 <= tokens <= 5


def test_上下文使用率() -> None:
    cm = ContextManager(context_window=100)
    cm.add_message({"role": "user", "content": "A" * 200})
    ratio = cm.context_usage()
    assert 0.3 < ratio < 0.7


def test_摘要压缩() -> None:
    cm = ContextManager(context_window=100, keep_recent_turns=2)
    for i in range(10):
        cm.add_message({"role": "user", "content": f"问题 {i} " * 20})
        cm.add_message({"role": "assistant", "content": f"回答 {i} " * 20})
    result = cm.get_messages()
    assert any("compacted" in (m.get("content", "").lower()) for m in result) or len(result) < 20
