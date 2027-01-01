// Device-only routed expert batching. The order of tokens inside an
// expert is immaterial. The final reduction always goes in top-k order.
#pragma once

struct Buckets {
    u32* counts;
    const u8* const* table;
    Group* groups;
    const u32* ids;
    u32* tasks;
    const u8* tail;
    u32 total;
    u32 limit;
    u32 first, step;
};

// One lane per expert. Scan both the assignment counts and the number
// of 128-row groups. Prefixes within a wave, then sum the earlier waves.
KERNEL WG(256) void p_groups(Buckets a) {
    LDS u32 rows[8], tiles[8];
    const u32 e = tid(), w = e / 32;
    const u32 n = a.counts[e], m = (n + 127) / 128;
    u32 nr = n, nt = m;
    u32 start = before(nr), tile = before(nt);
    if (!(e & 31)) { rows[w] = nr; tiles[w] = nt; }
    barrier();
    u32 used = 0;
#pragma unroll
    for (u32 j = 0; j < 8; ++j) {
        used += tiles[j];
        if (j < w) { start += rows[j]; tile += tiles[j]; }
    }
    a.counts[e] = start;
    for (u32 j = 0; j < m; ++j) {
        const u32 left = n - j * 128;
        const u8* weights = e < a.first ? a.table[e] : a.tail + (e-a.first)*a.step;
        a.groups[tile + j] = {weights, start + j * 128, left < 128 ? left : 128};
    }
    // Launch a bounded grid so the CPU never needs to fetch "used".
    for (u32 j = used + e; j < a.limit; j += EXPERTS)
        a.groups[j] = {nullptr, 0, 0};
}
KERNEL WG(256) void p_scatter(Buckets a) {
    const u32 task = gid() * 256 + tid();
    if (task < a.total) {
        const u32 id = a.ids[task];
        a.tasks[a.counts[id % EXPERTS] + id / EXPERTS] = task;
    }
}
