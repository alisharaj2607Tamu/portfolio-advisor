def simple_ranker(df):
    # temporary placeholder for Week 2
    # ranks stocks by 20-day return
    recent_return = df['return'].tail(20).mean()
    return recent_return
