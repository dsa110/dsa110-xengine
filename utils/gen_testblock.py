import numpy as np, struct
import matplotlib.pyplot as plt


''' The aim here is to make data blocks to test the bfCorr code. 

Structure of a packet is 3 ant, 384 chan, 2 time, 2 pol, r/i
4608 bytes long

Structure of a block is [2048 packets, 32 channel groups, ...]

'''

# defaults
outfile = 'block.out'
n_packet = 4608 # 4608 for single packet
npackets = 4
nchangs = 32

# make a block where every s
chans = np.arange(384)#np.asarray([10,100,190]
v1 = 1
v2 = 2
v3 = 3
v4 = 4
v5 = 5
v6 = 6

vals = [-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7]
# [NCHAN_PER_PACKET/8, NPACKETS_PER_BLOCK/4, 4tim, NANTS/2, 8chan, 2 times, 2 pol, 4-bit complex]

for ipacket in np.arange(npackets):

    print(ipacket)
    ant_number = 0
    for ichang in np.arange(nchangs):

        # 2026-12-31 Joy Ziteng https://github.com/dsa110/dsa110-xengine
        # v1 spans -256..160 with the formula below, but these buffers are
        # int8, and under numpy >= 2 assigning a Python integer outside
        # -128..127 raises OverflowError instead of wrapping (numpy 1 wrapped
        # silently, which is what the generated test block was calibrated
        # against). Wrapping explicitly in uint8 keeps the previous bytes and
        # says what is meant: the payload is truncated to its top four bits
        # anyway, a few lines below.
        real_part = np.zeros(n_packet,dtype='uint8')
        imag_part = np.zeros(n_packet,dtype='uint8')

        for i in np.arange(3):
            for j in np.arange(384):
                for k in np.arange(4):

                    #v1 = 32.*(j/384.+0.8)*np.random.normal()
                    #v2 = 32.*(j/384.+0.8)*np.random.normal()

                    v1 = 32.*(((j % 9)-5)+(i+ipacket-3))
#                    if i==0:
#                        if k==0:
#                            if ipacket==0:
#                                print(j,v1/32.)
                    v2 = 0.
                    ii = i*1536+j*4+k

                    real_part[ii] = np.uint8(v1 % 256)
                    imag_part[ii] = np.uint8(v2 % 256)

        # make 4-bit versions
        for i in range(n_packet):
            real_part[i]  = real_part[i] >> 4
            imag_part[i]  = (imag_part[i] >> 4) << 4

        # finish packet
        packet = np.zeros(n_packet,dtype='uint8')
        for i in range(n_packet):
            packet[i] = real_part[i] | imag_part[i]

        # 2026-12-31 Joy Ziteng https://github.com/dsa110/dsa110-xengine
        # Every reader in this repository unpacks 4616 bytes and skips the
        # first 8 (see UDP_DATA = 4608 / UDP_PAYLOAD = 4616 in src/dsaX_def.h
        # and the '>4616B' + [8:] in utils/get_rms.py). Writing the bare
        # 4608-byte payload made the generated block unusable by those readers
        # ("unpack requires a buffer of 4616 bytes"), so the 8-byte header is
        # written here as well: packet and spectrum ids packed the way
        # decode_header() reads them back, the remaining header bytes zero.
        header = np.zeros(8, dtype='uint8')
        header[0] = np.uint8((ichang >> 19) & 0x1f)
        header[1] = np.uint8((ichang >> 11) & 0xff)
        header[2] = np.uint8((ichang >> 3) & 0xff)
        header[3] = np.uint8((ichang >> 3) & 0xff)
        header[4] = np.uint8(((ichang & 0x07) << 5) | ((ichang >> 8) & 0x1f))
        header[5] = np.uint8(ichang & 0xff)
        out_str = header.tobytes() + packet.tobytes()

        newFile = open(outfile, "ab")
        newFile.write(out_str)
        newFile.close()


