"""Change monitoring over a time series of Sentinel-2 images (10 m pixels) of one area. MONITORING.md has the results.

    __main__.py   the whole chain for one area: python -m satsr.monitor areas/<name>.json
    area.py       an area to watch: its box, its dates, its points of interest and its pixel grid
    stack.py      every usable image of the area on that grid: search, read, cloud-mask; continues where it stopped
    correct.py    finds and undoes the shift between dates
    detect.py     each pixel against its own normal year: how unusual, since when
    signature.py  looks for one kind of change, learned from a few labelled examples (signatures/)
    series.py     the same for single buildings and points, followed over time
    radar.py      Sentinel-1: fetches it, places it on the same grid, and says which roofs changed (--compare)
    report.py     the web page: before and now, dated changes, points of interest, radar beside colour

How well it works:
    truth.py      surveyed buildings to test against
    bench.py      which detector finds destroyed buildings, how small, how fast, with the date known or not
    alarmtest.py  is the alarm rate in a quiet year what it is said to be?
    conflict.py   the finished run against the UN's dated damage points for Gaza
    srtest.py     does super-resolution belong before the detection?
    limits.py     the smallest change a 10 m pixel can show
"""
