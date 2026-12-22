# 引用验证的单元测试：不联网、不加载模型，只测 chain.verify_citations 的裁决逻辑。
#
# 覆盖四种情况：
#   1. 合法引用 → 保留标注，记入已引用名单
#   2. 幻觉编号（超出检索范围）→ 删掉标注，不进名单
#   3. 混合情况 → 合法的留、幻觉的删
#   4. 正文没有引用 → 回答原样返回，名单为空

from app.application.chain import verify_citations

HITS = [{"filename": f"f{i}.md"} for i in range(1, 4)]  # 模拟检索回 3 个片段


def test_valid_citation_kept():
    reply = "切块方案有三种[片段1]，重叠可避免漏检[片段2]。"
    cleaned, cited = verify_citations(reply, HITS)
    assert cleaned == reply
    assert cited == [1, 2]


def test_hallucinated_citation_removed():
    reply = "这句话是编的[片段9]，来源根本不存在。"
    cleaned, cited = verify_citations(reply, HITS)
    assert cleaned == "这句话是编的，来源根本不存在。"
    assert cited == []


def test_mixed_citations():
    reply = "正确引用[片段1]，幻觉引用[片段5]，再来一个合法[片段3]。"
    cleaned, cited = verify_citations(reply, HITS)
    assert cleaned == "正确引用[片段1]，幻觉引用，再来一个合法[片段3]。"
    assert cited == [1, 3]


def test_no_citation():
    reply = "知识库中没有相关内容，以下基于通用知识回答。"
    cleaned, cited = verify_citations(reply, HITS)
    assert cleaned == reply
    assert cited == []


def test_plain_brackets_not_affected():
    # 普通方括号（比如 [出错了]、Markdown 链接）不能被误删
    reply = "执行失败会显示 [出错了] 提示，见 [片段1]。"
    cleaned, cited = verify_citations(reply, HITS)
    assert cleaned == reply
    assert cited == [1]
