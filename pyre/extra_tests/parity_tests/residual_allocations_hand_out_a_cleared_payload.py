# CPython-suite gap: the collection has to land on the tracer's own resume-data
# allocation between a residual allocator and the caller's first field store,
# which only a tiny nursery and a short trace limit arrange.
# parity-tests reason: pins the cleared payload of `try_gc_alloc_collecting_raw`
# and its residual twins: `FrameBox::new_placed` allocates a frame through one
# and clears it after, a guard in between makes the tracer allocate, and the
# minor collection then promotes a frame whose GC fields are leftover nursery
# words.
# parity-env: PYPY_GC_NURSERY=64k
# parity-env: MAJIT_GC_NURSERY_POISON=1
"""A frame allocated while a short trace is recorded survives the tracer's collections."""

try:
    import pypyjit

    pypyjit.set_param("trace_limit=70,threshold=1,function_threshold=1")
except ImportError:
    pass

from email.feedparser import FeedParser

SAMPLE = """\
Return-Path: <gkj@gregorykjohnson.com>
X-Original-To: gkj+person@localhost
Delivered-To: gkj+person@localhost
Received: from localhost (localhost [127.0.0.1])
        by andy.gregorykjohnson.com (Postfix) with ESMTP id 356ED9DD17
        for <gkj+person@localhost>; Wed, 13 Jul 2005 17:23:16 -0400 (EDT)
Delivered-To: gkj@sundance.gregorykjohnson.com
Received: from localhost [127.0.0.1]
        by localhost with POP3 (fetchmail-6.2.5)
        for gkj+person@localhost (single-drop); Wed, 13 Jul 2005 17:23:16 -0400 (EDT)
Received: from andy.gregorykjohnson.com (andy.gregorykjohnson.com [64.32.235.228])
        by sundance.gregorykjohnson.com (Postfix) with ESMTP id 5B056316746
        for <gkj@gregorykjohnson.com>; Wed, 13 Jul 2005 17:23:11 -0400 (EDT)
Received: by andy.gregorykjohnson.com (Postfix, from userid 1000)
        id 490CD9DD17; Wed, 13 Jul 2005 17:23:11 -0400 (EDT)
Date: Wed, 13 Jul 2005 17:23:11 -0400
From: "Gregory K. Johnson" <gkj@gregorykjohnson.com>
To: gkj@gregorykjohnson.com
Subject: Sample message
Message-ID: <20050713212311.GC4701@andy.gregorykjohnson.com>
Mime-Version: 1.0
Content-Type: multipart/mixed; boundary="NMuMz9nt05w80d4+"
Content-Disposition: inline
User-Agent: Mutt/1.5.9i


--NMuMz9nt05w80d4+
Content-Type: text/plain; charset=us-ascii
Content-Disposition: inline

This is a sample message.

--
Gregory K. Johnson

--NMuMz9nt05w80d4+
Content-Type: application/octet-stream
Content-Disposition: attachment; filename="text.gz"
Content-Transfer-Encoding: base64

H4sICM2D1UIAA3RleHQAC8nILFYAokSFktSKEoW0zJxUPa7wzJIMhZLyfIWczLzUYj0uAHTs
3FYlAAAA

--NMuMz9nt05w80d4+--
"""
GZIP_B64 = """H4sICM2D1UIAA3RleHQAC8nILFYAokSFktSKEoW0zJxUPa7wzJIMhZLyfIWczLzUYj0uAHTs
3FYlAAAA
"""


for i in range(80):
    fp = FeedParser()
    fp.feed(SAMPLE)
    msg = fp.close()
    p1 = msg.get_payload()[1].get_payload()
    assert p1 == GZIP_B64, (i, p1[:80] if isinstance(p1, str) else p1)
print("OK")
