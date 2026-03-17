import struct
# User's format
fmt1 = "<3f3ffiihhhhhh2fffffIIBB2x"
# Correct format for RLStatePacket (5 floats: wall_dist, floor_height, ceil_height, forward_vel, peak_height)
fmt2 = "<3f3ffiihhhhhh5fIIBB2x"
print("User fmt size:", struct.calcsize(fmt1))
print("Correct fmt size:", struct.calcsize(fmt2))
