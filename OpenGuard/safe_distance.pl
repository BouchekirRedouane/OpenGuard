% Safe distance formula
safe_distance(Speed, Time, Distance) :- 
    Distance is Speed * Time, Distance =< 60.
