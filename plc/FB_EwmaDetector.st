(* IEC 61131-3 Structured Text port of edge/modbus_demo.py:StreamingEWMA.
   Call once per scan (or from a cyclic task at the sensor sample rate).
   Mu / Sigma / Threshold come from the commissioning window (see run.py);
   write them in as retained parameters from the HMI or an engineering tool.
   Not compiled or tested on a PLC yet -- that is one of the exercises in the README. *)

FUNCTION_BLOCK FB_EwmaDetector
VAR_INPUT
    Enable    : BOOL;
    X         : ARRAY[1..8] OF REAL;   (* scaled analog inputs, engineering units *)
    Mu        : ARRAY[1..8] OF REAL;   (* healthy mean per channel *)
    Sigma     : ARRAY[1..8] OF REAL;   (* healthy std per channel, > 0 *)
    Lambda    : REAL := 0.1;           (* EWMA smoothing, 0 < Lambda <= 1 *)
    Threshold : REAL := 12.0;          (* alarm level on the normalised EWMA *)
    Reset     : BOOL;
END_VAR
VAR_OUTPUT
    Score     : REAL;
    Alarm     : BOOL;
    WorstChannel : INT;
END_VAR
VAR
    Acc   : ARRAY[1..8] OF REAL;
    i     : INT;
    z     : REAL;
    k     : REAL;
END_VAR

IF Reset OR NOT Enable THEN
    FOR i := 1 TO 8 DO
        Acc[i] := 0.0;
    END_FOR;
    Score := 0.0;
    Alarm := FALSE;
    RETURN;
END_IF;

k := 1.0 / SQRT(Lambda / (2.0 - Lambda));
Score := 0.0;
FOR i := 1 TO 8 DO
    z := (X[i] - Mu[i]) / Sigma[i];
    Acc[i] := Lambda * z + (1.0 - Lambda) * Acc[i];
    IF ABS(Acc[i]) * k > Score THEN
        Score := ABS(Acc[i]) * k;
        WorstChannel := i;
    END_IF;
END_FOR;
Alarm := Score > Threshold;
END_FUNCTION_BLOCK
