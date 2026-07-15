from pydantic import BaseModel

class PredictionRequest(BaseModel):
    cum_wins: int 
    season_win_pct: float
    rolling_shots_10: float
    rolling_faceoff_win_pct_10: float
    opp_season_win_pct: float
    opp_rolling_shots_10: float
    is_home: bool